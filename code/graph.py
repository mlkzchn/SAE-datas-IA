"""Nombre de supercalculateurs par pays (sortie de Data.py), en diagramme en barres.

Lancer depuis n'importe où :  python code/graph.py
"""
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

# Dossier donnees/ du dépôt, trouvé depuis l'emplacement du script.
DONNEES = Path(__file__).resolve().parent.parent / "donnees"

df = pd.read_csv(DONNEES / "gpu_clusters_filtre.csv")
# Nombre de supercalculateurs par pays, du plus fréquent au moins fréquent (le premier est le mode).
par_pays = df["Country"].value_counts()

plt.figure(figsize=(10, 6))
par_pays.plot(kind="bar", color="skyblue", edgecolor="black")
plt.title("Répartition des clusters par pays (Fréquences et Mode)", fontsize=14)
plt.xlabel("Pays", fontsize=12)
plt.ylabel("Nombre d'occurrences", fontsize=12)
# Noms de pays inclinés pour qu'ils ne se chevauchent pas.
plt.xticks(rotation=45, ha="right")
plt.tight_layout()
plt.show()
