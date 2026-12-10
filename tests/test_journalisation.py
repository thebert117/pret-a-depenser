"""Tests de la journalisation : format JSON valide et contenu des événements."""
import json
import logging
import sys

import numpy as np
import pandas as pd

from api.journalisation import FormateurJSON
from src.predict import OBLIGATOIRES, extraire_features_suivies


def evenements(caplog, type_evenement):
    return [r.donnees for r in caplog.records if getattr(r, "donnees", {}).get("type") == type_evenement]


# ---------- Format ----------

def test_formateur_produit_une_ligne_json_valide():
    record = logging.LogRecord("test", logging.INFO, __file__, 1, "prediction", None, None)
    record.donnees = {"type": "prediction", "probabilite_defaut": 0.05}
    entree = json.loads(FormateurJSON().format(record))
    assert entree["severity"] == "INFO"
    assert entree["message"] == "prediction"
    assert entree["probabilite_defaut"] == 0.05
    assert entree["revision"] == "local"
    assert "horodatage" in entree


def test_formateur_inclut_la_trace_des_exceptions():
    try:
        raise ValueError("panne simulée")
    except ValueError:
        record = logging.LogRecord("test", logging.ERROR, __file__, 1, "erreur", None, sys.exc_info())
    entree = json.loads(FormateurJSON().format(record))
    assert "ValueError" in entree["exception"]


def test_extraire_features_suivies_convertit_nan_en_null():
    X = pd.DataFrame([{"A": np.float32(0.5), "B": np.nan, "C": np.int64(1)}])
    assert extraire_features_suivies(X, ["A", "B"]) == {"A": 0.5, "B": None}


# ---------- Contenu ----------

def test_prediction_client_journalisee(client, headers, caplog):
    with caplog.at_level(logging.INFO):
        client.post("/predict/client", json={"sk_id_curr": 100001}, headers=headers)
    predictions = evenements(caplog, "prediction")
    assert len(predictions) == 1
    p = predictions[0]
    assert p["route"] == "/predict/client"
    assert p["sk_id_curr"] == 100001
    assert p["decision"] in {"accordé", "refusé"}
    assert len(p["features"]) > 0
    json.dumps(p, allow_nan=False)  # échoue si un NaN subsiste


def test_valeurs_manquantes_journalisees_en_null(client, headers, features_valides, caplog):
    minimal = {k: features_valides[k] for k in OBLIGATOIRES}
    with caplog.at_level(logging.INFO):
        client.post("/predict", json={"sk_id_curr": 100001, "features": minimal}, headers=headers)
    p = evenements(caplog, "prediction")[0]
    assert None in p["features"].values()
    json.dumps(p, allow_nan=False)
    assert p["sk_id_curr"] == 100001


def test_requete_en_erreur_journalisee(client, caplog):
    with caplog.at_level(logging.INFO):
        client.post("/predict/client", json={"sk_id_curr": 100001})  # sans clé
    requetes = evenements(caplog, "requete")
    assert requetes[-1]["statut"] == 401
    assert requetes[-1]["latence_ms"] >= 0