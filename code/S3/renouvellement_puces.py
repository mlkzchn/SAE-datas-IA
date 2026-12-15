"""Crée les renouvellements des puces : chaque supercalculateur remplace ses puces tous les 5 ans, jusqu'en 2050.

Lancer :  python code/S3/renouvellement_puces.py
Lit donnees/gpu_clusters_filtre.csv, écrit donnees/gpu_clusters_renouvellement.csv.
"""
from pathlib import Path

import pandas as pd

# Modélisation du renouvellement des puces : chaque datacenter remplace toutes ses puces
# tous les 5 ans (même nombre de puces), jusqu'en 2050.

INTERVALLE = 5      # années entre deux renouvellements
ANNEE_FIN = 2050    # dernière année modélisée (incluse)

DONNEES = Path(__file__).resolve().parents[2] / "donnees"
SOURCE = DONNEES / "gpu_clusters_filtre.csv"
SORTIE = DONNEES / "gpu_clusters_renouvellement.csv"

# Chaque ligne du CSV d'origine est un datacenter (pas de dédoublonnage : plusieurs
# datacenters différents peuvent porter le même nom, ex. "Anonymized Chinese System")
originaux = pd.read_csv(SOURCE)
originaux["ID datacenter"] = range(len(originaux))
originaux["Type point"] = "Original"
originaux["Numero renouvellement"] = 0
originaux["Date mise en service initiale"] = originaux["First Operational Date"]

dates_initiales = pd.to_datetime(originaux["First Operational Date"], errors="coerce")

# Les renouvellements sont générés UNIQUEMENT à partir des datacenters d'origine :
# on ne boucle jamais sur les points créés, donc un renouvellement n'engendre pas
# d'autres renouvellements. Le n-ième renouvellement est simplement date initiale + n*5 ans.
renouvellements = []
n = 1
while True:
    dates = dates_initiales + pd.DateOffset(years=n * INTERVALLE)
    a_garder = dates.dt.year <= ANNEE_FIN  # False aussi pour les dates manquantes
    if not a_garder.any():
        break

    copie = originaux[a_garder].copy()
    copie["First Operational Date"] = dates[a_garder].dt.strftime("%Y-%m-%d")
    copie["First Operational Year"] = dates[a_garder].dt.year
    copie["Type point"] = "Renouvellement"
    copie["Numero renouvellement"] = n
    # Le nombre de puces (et les autres colonnes) restent identiques à l'original
    renouvellements.append(copie)
    n += 1

resultat = pd.concat([originaux, *renouvellements], ignore_index=True)
resultat = resultat.sort_values(["ID datacenter", "Numero renouvellement"])
resultat.to_csv(SORTIE, index=False)

sans_date = dates_initiales.isna().sum()
print(f"Datacenters d'origine        : {len(originaux)}")
print(f"  dont sans date (non renouvelés) : {sans_date}")
print(f"Points de renouvellement créés : {len(resultat) - len(originaux)}")
print(f"Total de points               : {len(resultat)}")
print(f"Fichier écrit : {SORTIE}")
