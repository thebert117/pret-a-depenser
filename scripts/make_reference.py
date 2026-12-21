"""Crée le jeu de référence pour l'analyse du drift :
l'intégralité de train_final (données d'entraînement), limitée aux features suivies.
"""
import json
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]

suivies = json.loads((ROOT / "src" / "features_suivies.json").read_text(encoding="utf-8"))
reference = pd.read_parquet(ROOT / "data" / "processed" / "train_final.parquet", columns=suivies)

sortie = ROOT / "data" / "processed" / "reference.parquet"
reference.to_parquet(sortie, index=False)
print(f"Référence : {len(reference)} dossiers × {len(suivies)} features → {sortie}")