"""Ajoute le mois de mise en service (colonne « First Operational Month ») à code/S3/gpu_clusters_filtre.csv.

Lancer depuis n'importe où :  python code/S3/ajout_annee.py
Attention : le fichier est modifié sur place (le relancer ne change rien de plus).
"""
from pathlib import Path

import pandas as pd

# Copie de travail de la séance 3, rangée à côté du script.
CSV = Path(__file__).resolve().parent / "gpu_clusters_filtre.csv"
df = pd.read_csv(CSV)

# Mois (1 à 12) de la date de mise en service, utilisé pour les classes mensuelles des nuages de points.
df["First Operational Month"] = pd.to_datetime(df["First Operational Date"]).dt.month
df.to_csv(CSV, index=False)
