"""Dashboard de monitoring de l'API de scoring crédit.

Prérequis : python monitoring/analyse.py (génère les synthèses et les rapports Evidently)
Lancement : streamlit run monitoring/dashboard.py
"""
import sys
from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st

sys.path.append(str(Path(__file__).resolve().parent))
from analyse import RAPPORTS, charger_donnees, valeurs_manquantes  # noqa: E402

SEUIL_METIER = 0.08

st.set_page_config(page_title="Monitoring scoring crédit", layout="wide")
st.title("Monitoring de l'API de scoring crédit")

if not (RAPPORTS / "synthese_drift.csv").exists():
    st.error("Synthèses absentes : lancer d'abord python monitoring/analyse.py")
    st.stop()


@st.cache_data
def donnees():
    predictions, requetes, reference = charger_donnees()
    indicateurs = pd.read_csv(RAPPORTS / "indicateurs_operationnels.csv")
    drift = pd.read_csv(RAPPORTS / "synthese_drift.csv")
    manquantes = valeurs_manquantes(predictions, reference)
    return predictions, requetes, indicateurs, drift, manquantes


predictions, requetes, indicateurs, drift, manquantes = donnees()

# ---------- Vue d'ensemble ----------
c1, c2, c3, c4, c5 = st.columns(5)
c1.metric("Prédictions", f"{len(predictions):,}".replace(",", " "))
c2.metric("Taux d'erreur", f"{100 * (requetes['statut'] >= 400).mean():.2f} %")
c3.metric("Latence p95", f"{requetes['latence_ms'].quantile(0.95):.0f} ms")
c4.metric("Inférence médiane", f"{predictions['temps_inference_ms'].median():.0f} ms")
c5.metric("Taux de refus", f"{100 * (predictions['decision'] == 'refusé').mean():.1f} %")

st.subheader("Indicateurs par période")
st.dataframe(indicateurs, hide_index=True, width="stretch")

# ---------- Scores et latence ----------
gauche, droite = st.columns(2)

scores = px.histogram(
    predictions, x="probabilite_defaut", color="periode", nbins=50,
    barmode="overlay", histnorm="probability", title="Distribution des scores prédits",
)
scores.add_vline(x=SEUIL_METIER, line_dash="dash", annotation_text="seuil 0,08")
gauche.plotly_chart(scores, width="stretch")

latence = px.box(requetes, x="periode", y="latence_ms", title="Latence des requêtes (ms)")
droite.plotly_chart(latence, width="stretch")

# ---------- Dérive des données ----------
st.subheader("Dérive des données (référence : données d'entraînement)")
st.caption("Méthode et seuil choisis automatiquement par Evidently pour chaque feature")

derivees = drift.groupby("periode")["derive"].sum().astype(int)
colonnes = st.columns(len(derivees))
for colonne, (periode, nb) in zip(colonnes, derivees.items()):
    colonne.metric(periode, f"{nb} / {drift['feature'].nunique()} en dérive")

scores_drift = drift.pivot(index="feature", columns="periode", values="score")
carte = px.imshow(scores_drift, text_auto=".3f", color_continuous_scale="Reds", aspect="auto",
                  title="Score de dérive par feature et par période")
st.plotly_chart(carte, width="stretch")

with st.expander("Méthode choisie par Evidently pour chaque feature"):
    st.dataframe(drift.drop_duplicates("feature")[["feature", "methode", "seuil"]],
                 hide_index=True, width="stretch")

with st.expander("Valeurs manquantes par feature (%)"):
    st.dataframe(manquantes, width="stretch")

# ---------- Rapport Evidently ----------
st.subheader("Rapport Evidently détaillé")
periode = st.selectbox("Période", sorted(drift["periode"].unique()))
fichier = RAPPORTS / f"drift_{periode}.html"
if fichier.exists():
    st.iframe(fichier, height=900)
else:
    st.info("Rapport absent : lancer d'abord python monitoring/analyse.py")