"""Extrait les features les plus importantes du modèle champion (gain LightGBM)
et les enregistre dans src/features_suivies.json : ce sont les features journalisées en production.
"""
import json
from pathlib import Path

import mlflow.pyfunc
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
NB_FEATURES = 20
OBLIGATOIRES = ["AMT_INCOME_TOTAL", "AMT_CREDIT", "AMT_ANNUITY", "DAYS_BIRTH"]

modele = mlflow.pyfunc.load_model(str(ROOT / "model"))
wrapper = modele.unwrap_python_model()

# On cherche le LGBMClassifier dans les attributs du wrapper ScoringCredit
candidats = [v for v in vars(wrapper).values() if hasattr(v, "booster_")]
if not candidats:
    raise SystemExit(f"LGBMClassifier introuvable. Attributs du wrapper : {list(vars(wrapper))}")
booster = candidats[0].booster_

importance = pd.Series(
    booster.feature_importance(importance_type="gain"), index=booster.feature_name()
).sort_values(ascending=False)

top = importance.head(NB_FEATURES).index.tolist()
suivies = list(dict.fromkeys(top + OBLIGATOIRES))  # sans doublon, ordre conservé

sortie = ROOT / "src" / "features_suivies.json"
sortie.write_text(json.dumps(suivies, indent=2), encoding="utf-8")
print(importance.head(NB_FEATURES))
print(f"\n{len(suivies)} features suivies → {sortie}")