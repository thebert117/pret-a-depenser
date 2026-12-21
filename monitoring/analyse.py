"""Analyse automatique des données de production de l'API de scoring.

Entrées :
  data/production/predictions.csv      export BigQuery, une ligne par prédiction
  data/production/requetes.csv         export BigQuery, une ligne par requête
  data/processed/reference.parquet     données d'entraînement (features suivies)
  monitoring/simulation_periodes.json  horaires des périodes
Sorties :
  monitoring/rapports/indicateurs_operationnels.csv
  monitoring/rapports/synthese_drift.csv
  monitoring/rapports/drift_periode_X.html   (rapports Evidently détaillés)

La détection du drift est entièrement confiée à Evidently : pour chaque feature,
il choisit le test adapté au type de la colonne et à la taille des données.

Usage : python monitoring/analyse.py
"""
import json
from pathlib import Path

import pandas as pd
from evidently import Report
from evidently.presets import DataDriftPreset

ROOT = Path(__file__).resolve().parents[1]
PRODUCTION = ROOT / "data" / "production"
RAPPORTS = ROOT / "monitoring" / "rapports"

# Au-delà, une requête est considérée comme lente
SEUIL_LATENCE_MS = 1000

FEATURES = json.loads((ROOT / "src" / "features_suivies.json").read_text(encoding="utf-8"))


# ---------- Chargement ----------

def charger_periodes():
    periodes = json.loads((ROOT / "monitoring" / "simulation_periodes.json").read_text(encoding="utf-8"))
    return {nom: (pd.Timestamp(p["debut"]), pd.Timestamp(p["fin"])) for nom, p in periodes.items()}


def attribuer_periode(df, periodes):
    """Associe chaque ligne à sa période ; les lignes hors périodes sont écartées."""
    df = df.copy()
    df["periode"] = None
    for nom, (debut, fin) in periodes.items():
        df.loc[df["timestamp"].between(debut, fin), "periode"] = nom
    return df.dropna(subset=["periode"])


def harmoniser_colonnes(df):
    """Rétablit la casse exacte des noms de features si l'export l'a modifiée."""
    correspondance = {f.lower(): f for f in FEATURES}
    return df.rename(columns=lambda c: correspondance.get(c.lower(), c))


def charger_donnees():
    periodes = charger_periodes()
    predictions = harmoniser_colonnes(pd.read_csv(PRODUCTION / "predictions.csv"))
    requetes = pd.read_csv(PRODUCTION / "requetes.csv")
    for df in (predictions, requetes):
        df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True, format="mixed")
    reference = pd.read_parquet(ROOT / "data" / "processed" / "reference.parquet")
    return attribuer_periode(predictions, periodes), attribuer_periode(requetes, periodes), reference


# ---------- Indicateurs opérationnels ----------

def metriques_operationnelles(predictions, requetes):
    """Une ligne par période : volume, erreurs, latence, temps d'inférence, scores."""
    lignes = []
    for periode, req in requetes.groupby("periode"):
        pred = predictions[predictions["periode"] == periode]
        lignes.append({
            "periode": periode,
            "requetes": len(req),
            "erreurs": int((req["statut"] >= 400).sum()),
            "taux_erreur_%": round(100 * (req["statut"] >= 400).mean(), 2),
            "latence_p50_ms": round(req["latence_ms"].median(), 1),
            "latence_p95_ms": round(req["latence_ms"].quantile(0.95), 1),
            "latence_max_ms": round(req["latence_ms"].max(), 1),
            "requetes_lentes": int((req["latence_ms"] > SEUIL_LATENCE_MS).sum()),
            "inference_p50_ms": round(pred["temps_inference_ms"].median(), 1),
            "score_moyen": round(pred["probabilite_defaut"].mean(), 4),
            "taux_refus_%": round(100 * (pred["decision"] == "refusé").mean(), 1),
        })
    return pd.DataFrame(lignes)


# ---------- Dérive des données (Evidently) ----------

def analyser_drift(predictions, reference):
    """Lance Evidently pour chaque période : rapport HTML + résultats par feature.

    Evidently choisit lui-même la méthode (selon le type de colonne et le volume),
    calcule un score et conclut à une dérive si le score dépasse son seuil.
    """
    lignes = []
    for periode, courant in predictions.groupby("periode"):
        resultat = Report([DataDriftPreset()]).run(
            current_data=courant[FEATURES], reference_data=reference[FEATURES]
        )
        resultat.save_html(str(RAPPORTS / f"drift_{periode}.html"))

        for metrique in resultat.dict()["metrics"]:
            config = metrique["config"]
            if config["type"].endswith("ValueDrift"):
                lignes.append({
                    "periode": periode,
                    "feature": config["column"],
                    "methode": config["method"],
                    "seuil": config["threshold"],
                    "score": round(metrique["value"], 4),
                    "derive": metrique["value"] >= config["threshold"],
                })
    return pd.DataFrame(lignes)


def valeurs_manquantes(predictions, reference):
    """Taux de valeurs manquantes (%) : référence vs chaque période."""
    tableau = {"reference": reference[FEATURES].isna().mean() * 100}
    for periode, courant in predictions.groupby("periode"):
        tableau[periode] = courant[FEATURES].isna().mean() * 100
    return pd.DataFrame(tableau).round(1)


# ---------- Exécution ----------

if __name__ == "__main__":
    RAPPORTS.mkdir(parents=True, exist_ok=True)
    predictions, requetes, reference = charger_donnees()
    print(f"{len(predictions)} prédictions et {len(requetes)} requêtes réparties en périodes")
    print(f"Référence : {len(reference)} dossiers d'entraînement\n")

    indicateurs = metriques_operationnelles(predictions, requetes)
    indicateurs.to_csv(RAPPORTS / "indicateurs_operationnels.csv", index=False)
    print("=== Indicateurs opérationnels par période ===")
    print(indicateurs.to_string(index=False))

    drift = analyser_drift(predictions, reference)
    drift.to_csv(RAPPORTS / "synthese_drift.csv", index=False)

    print("\n=== Méthode choisie par Evidently pour chaque feature ===")
    print(drift.drop_duplicates("feature")[["feature", "methode", "seuil"]].to_string(index=False))

    print("\n=== Score de dérive par feature et par période ===")
    print(drift.pivot(index="feature", columns="periode", values="score").to_string())

    print("\n=== Features en dérive ===")
    for periode, groupe in drift.groupby("periode"):
        derivees = groupe.loc[groupe["derive"], "feature"].tolist()
        print(f"  {periode} : {len(derivees)}/{len(groupe)} {derivees if derivees else ''}")

    print("\n=== Valeurs manquantes (%) ===")
    print(valeurs_manquantes(predictions, reference).to_string())

    print(f"\nRapports Evidently et synthèses → {RAPPORTS}")