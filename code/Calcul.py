"""Statistiques descriptives des supercalculateurs filtrés (sortie de Data.py).

Lancer depuis n'importe où :  python code/Calcul.py
"""
from pathlib import Path

import pandas as pd

# Dossier donnees/ du dépôt, trouvé depuis l'emplacement du script.
DONNEES = Path(__file__).resolve().parent.parent / "donnees"
SEPARATEUR = "\n" + "-" * 40 + "\n"

pd.set_option("display.float_format", "{:.2f}".format)   # pas de notation scientifique
df = pd.read_csv(DONNEES / "gpu_clusters_filtre.csv")


# Mode : la valeur la plus fréquente (utile pour les colonnes de texte : type de puce, pays...).
def mode(titre, colonne, fin=SEPARATEUR):
    print(f"--- {titre} ---")
    print(df[colonne].mode())
    print(fin)


# Pour les colonnes numériques ; les valeurs illisibles deviennent NaN et sont ignorées.
def moyenne_mediane(titre, colonne):
    serie = pd.to_numeric(df[colonne], errors="coerce")
    print(f"--- {titre} ---")
    print(f"Moyenne : {serie.mean():.2f}")
    print(f"Médiane : {serie.median():.2f}")
    print(SEPARATEUR)


print("=" * 40)
print("       STATISTIQUES DU DATASET          ")
print("=" * 40 + "\n")

mode("1. Chip Type (Mode)", "Chip type (primary)")

# Nombre de puces : la colonne la plus importante, donc toutes les statistiques.
# Moyenne bien plus haute que la médiane = quelques très gros supercalculateurs.
cq = df["Chip quantity (primary)"]
print("--- 2. Chip Quantity ---")
print(f"Moyenne (Mean)     : {cq.mean():.2f}")
print(f"Mode               :\n{cq.mode()}")
print(f"Q1 (25%)           : {cq.quantile(0.25):.2f}")
print(f"Médiane (50%)      : {cq.median():.2f}")
print(f"Q3 (75%)           : {cq.quantile(0.75):.2f}")
print(f"Écart-type (Std)   : {cq.std():.2f}")
print(f"Variance (Var)     : {cq.var():.2f}")
print(SEPARATEUR)

mode("3. Country (Mode)", "Country")
mode("4. Owner (Mode)", "Owner")
moyenne_mediane("5. First Operational Date", "First Operational Date")
moyenne_mediane("6. Power Capacity (MW)", "Power Capacity (MW)")
mode("7. Location (Mode)", "Location", fin="\n" + "=" * 40)
