"""Réserves mondiales de chaque minerai selon les éditions USGS, sur un seul graphique (échelle log).

Lancer :  python code/S3/nuage_reserves_minerais.py
Lit code/S3/usgs_reserves_historique.csv (copie de la séance 3).
"""
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

# Chemin du CSV relatif à ce fichier (fonctionne quel que soit le dossier de lancement)
CSV = Path(__file__).resolve().parent / "usgs_reserves_historique.csv"
df = pd.read_csv(CSV)

# Les unités ne sont pas les mêmes selon le minerai ("t" ou "milliers de t")
# -> tout est converti en tonnes pour pouvoir comparer
facteur = df["unite"].map({"t": 1, "milliers de t": 1000})
df["reserves_t"] = df["reserves"] * facteur

print(df.pivot(index="annee_donnees", columns="minerai", values="reserves_t").to_string())

# Une couleur par minerai (palette qualitative de 10 couleurs bien distinctes)
minerais = sorted(df["minerai"].unique())
couleurs = plt.get_cmap("tab10")

plt.figure(figsize=(11, 6))
for i, minerai in enumerate(minerais):
    d = df[df["minerai"] == minerai].sort_values("annee_donnees")
    couleur = couleurs(i)

    # Valeurs exactes : point plein
    exact = d[d["au_moins"] == 0]
    plt.scatter(exact["annee_donnees"], exact["reserves_t"], color=couleur, s=45, label=minerai)

    # Valeurs "au moins" (borne basse donnée par l'USGS) : point creux de la même couleur
    borne = d[d["au_moins"] == 1]
    plt.scatter(borne["annee_donnees"], borne["reserves_t"], facecolors="none",
                edgecolors=couleur, s=45, linewidths=1.5)

# Les réserves vont de ~40 000 t (or) à ~1 milliard de t (cuivre) -> échelle logarithmique
plt.yscale("log")
plt.xticks(sorted(df["annee_donnees"].unique()))
plt.xlabel("Année des données")
plt.ylabel("Réserves mondiales (tonnes, échelle log)")
plt.title("Évolution des réserves mondiales par minerai (USGS)")
plt.grid(alpha=0.3, which="both")

# Légende : une entrée par minerai + explication du point creux
plt.scatter([], [], facecolors="none", edgecolors="grey", s=45, linewidths=1.5,
            label="Point creux = « au moins »")
plt.legend(bbox_to_anchor=(1.02, 1), loc="upper left")
plt.tight_layout()
plt.show()
