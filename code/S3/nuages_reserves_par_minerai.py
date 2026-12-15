"""Réserves de chaque minerai sur un graphique séparé, avec une régression log-linéaire (taux par an).

Lancer :  python code/S3/nuages_reserves_par_minerai.py
Lit code/S3/usgs_reserves_historique.csv (copie de la séance 3).
"""
import math
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

# Chemin du CSV relatif à ce fichier (fonctionne quel que soit le dossier de lancement)
CSV = Path(__file__).resolve().parent / "usgs_reserves_historique.csv"
df = pd.read_csv(CSV)

# Une couleur par minerai (mêmes couleurs que dans nuage_reserves_minerais.py)
minerais = sorted(df["minerai"].unique())
couleurs = plt.get_cmap("tab10")

# Une grille de petits graphiques : un nuage de points par minerai
nb_colonnes = 3
nb_lignes = math.ceil(len(minerais) / nb_colonnes)
fig, axes = plt.subplots(nb_lignes, nb_colonnes, figsize=(14, 4 * nb_lignes), sharex=True)
axes = axes.flatten()

annees = sorted(df["annee_donnees"].unique())
t_courbe = np.linspace(min(annees), max(annees), 200)  # pour tracer une courbe lisse
resultats = []

for i, minerai in enumerate(minerais):
    ax = axes[i]
    d = df[df["minerai"] == minerai].sort_values("annee_donnees")
    couleur = couleurs(i)
    unite = d["unite"].iloc[0]  # chaque minerai garde son unité d'origine

    # Valeurs exactes : point plein
    exact = d[d["au_moins"] == 0]
    ax.scatter(exact["annee_donnees"], exact["reserves"], color=couleur, s=50)

    # Valeurs "au moins" (borne basse donnée par l'USGS) : point creux de la même couleur
    borne = d[d["au_moins"] == 1]
    ax.scatter(borne["annee_donnees"], borne["reserves"], facecolors="none",
               edgecolors=couleur, s=50, linewidths=1.5)

    # --- Régression log-linéaire : ln(réserves) = a * année + b ---
    # Revient à un modèle exponentiel : réserves = exp(b) * exp(a * année)
    # -> les réserves sont multipliées par exp(a) chaque année (taux = exp(a) - 1)
    # Les valeurs « au moins » sont incluses dans l'ajustement.
    x = d["annee_donnees"].to_numpy()
    ln_y = np.log(d["reserves"].to_numpy())
    a, b = np.polyfit(x, ln_y, 1)
    ln_pred = a * x + b
    r2 = 1 - np.sum((ln_y - ln_pred) ** 2) / np.sum((ln_y - ln_y.mean()) ** 2)
    taux = math.exp(a) - 1
    resultats.append((minerai, a, b, taux * 100, r2))

    ax.plot(t_courbe, np.exp(a * t_courbe + b), color=couleur, linestyle="--", linewidth=1.2)
    ax.text(0.03, 0.05, f"{taux * 100:+.2f} % / an\nR² = {r2:.2f}",
            transform=ax.transAxes, fontsize=9,
            bbox=dict(facecolor="white", edgecolor=couleur, alpha=0.8))

    ax.set_title(minerai, color=couleur, fontweight="bold")
    ax.set_ylabel(f"Réserves ({unite})")
    ax.set_ylim(bottom=0)  # axe partant de 0 pour ne pas exagérer les variations
    ax.ticklabel_format(axis="y", style="plain")
    ax.set_xticks(annees)
    ax.tick_params(axis="x", labelbottom=True)
    ax.grid(alpha=0.3)

# Masque les cases vides de la grille s'il y en a
for ax in axes[len(minerais):]:
    ax.set_visible(False)

print("Régression log-linéaire : ln(réserves) = a * année + b")
print(pd.DataFrame(resultats, columns=["minerai", "a", "b", "taux %/an", "R² (log)"])
      .sort_values("taux %/an", ascending=False).to_string(index=False, float_format="%.4f"))

fig.suptitle("Évolution des réserves mondiales par minerai (USGS)\n"
             "Point creux = valeur « au moins » — pointillés = régression log-linéaire",
             fontsize=13)
fig.tight_layout()
plt.show()
