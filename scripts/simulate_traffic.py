"""Simule le trafic de production de Crédit Express sur l'API déployée.

Des dossiers réels de test_final (jamais vus par le modèle) sont envoyés un par un à POST /predict :
identifiant du dossier + ligne de 796 variables, comme le ferait le système amont.

Les données ne contiennent pas de date de demande : les dossiers sont répartis
aléatoirement en 4 périodes successives, analysées ensuite comme des semaines de production.
Les horaires de chaque période sont enregistrés dans monitoring/simulation_periodes.json.

Usage (Git Bash) :
  export API_URL=https://api-scoring-rg5heva2aq-ew.a.run.app
  export API_KEY_PROD=ta_cle_de_production
  python scripts/simulate_traffic.py
"""
import json
import os
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
import requests

ROOT = Path(__file__).resolve().parents[1]
URL = os.environ["API_URL"].rstrip("/")
CLE = os.environ["API_KEY_PROD"]

N_PERIODES = 4
N_PAR_PERIODE = 2500

# Colonnes attendues par le modèle (identiques à l'échantillon) + SK_ID_CURR
colonnes = pd.read_parquet(ROOT / "data" / "sample" / "clients_sample.parquet").columns.tolist()
dossiers = pd.read_parquet(ROOT / "data" / "processed" / "test_final.parquet", columns=colonnes)
tirage = dossiers.sample(n=N_PERIODES * N_PAR_PERIODE, random_state=42)

session = requests.Session()
session.headers["X-API-Key"] = CLE
statuts = Counter()


def maintenant():
    return datetime.now(timezone.utc).isoformat()


def envoyer_dossier(ligne):
    variables = {col: None if pd.isna(v) else float(v) for col, v in ligne.drop("SK_ID_CURR").items()}
    corps = {"sk_id_curr": int(ligne["SK_ID_CURR"]), "features": variables}
    try:
        reponse = session.post(f"{URL}/predict", json=corps, timeout=60)
        statuts[reponse.status_code] += 1
    except requests.RequestException as erreur:
        statuts["exception"] += 1
        print(f"  Exception : {erreur}")


periodes = {}
for p in range(N_PERIODES):
    nom = f"periode_{p + 1}"
    lot = tirage.iloc[p * N_PAR_PERIODE:(p + 1) * N_PAR_PERIODE]
    print(f"\n{nom} : {len(lot)} dossiers")
    debut = maintenant()
    for i, (_, ligne) in enumerate(lot.iterrows(), start=1):
        envoyer_dossier(ligne)
        if i % 250 == 0:
            print(f"  {i}/{len(lot)}  statuts : {dict(statuts)}")
    periodes[nom] = {"debut": debut, "fin": maintenant(), "nb_dossiers": len(lot)}

sortie = ROOT / "monitoring" / "simulation_periodes.json"
sortie.write_text(json.dumps(periodes, indent=2, ensure_ascii=False), encoding="utf-8")
print(f"\nTerminé. Statuts : {dict(statuts)}")
print(f"Horaires des périodes → {sortie}")