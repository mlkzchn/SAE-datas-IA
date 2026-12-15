"""Filtre le fichier des supercalculateurs d'Epoch AI : garde 9 colonnes sur 57.

Lancer depuis n'importe où :  python code/Data.py
Lit donnees/epoch_gpu_clusters.csv, écrit donnees/gpu_clusters_filtre.csv.
"""
from pathlib import Path

import pandas as pd

# Dossier donnees/ du dépôt, trouvé depuis l'emplacement du script.
DONNEES = Path(__file__).resolve().parent.parent / "donnees"

# Les 9 colonnes utiles pour l'analyse : nom, type et nombre de puces, lieu, propriétaire, date, puissance.
COLONNES = [
    "Name",
    "Chip type (primary)",
    "Chip quantity (primary)",
    "Country",
    "Owner",
    "First Operational Date",
    "Power Capacity (MW)",
    "Location",
    "Energy Efficiency",
]

# low_memory=False : lit le fichier d'un bloc, pour que pandas devine un seul type par colonne.
df = pd.read_csv(DONNEES / "epoch_gpu_clusters.csv", low_memory=False)
df[COLONNES].to_csv(DONNEES / "gpu_clusters_filtre.csv", index=False)
print(f"{len(df)} lignes, {len(COLONNES)} colonnes -> donnees/gpu_clusters_filtre.csv")
