"""Renouvellement des puces des supercalculateurs : nuage de points et modèle récursif jusqu'en 2050.

Lancer :  python code/S3/graphique_renouvellement.py  (après renouvellement_puces.py)
Lit donnees/gpu_clusters_renouvellement.csv et affiche deux graphiques.
"""
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.ticker import FuncFormatter

# Visualise les données avec renouvellement (fichier créé par renouvellement_puces.py)
# 1) Nuage de points : un point par datacenter et par renouvellement (date, nombre de puces)
# 2) Modèle récursif : prédit les années futures, réintègre chaque prédiction dans le modèle
#    et renouvelle aussi les puces prédites tous les 5 ans -> la pente augmente au fil du temps.

INTERVALLE = 5      # années entre deux renouvellements
ANNEE_FIN = 2050    # dernière année prédite (incluse)

CSV = Path(__file__).resolve().parents[2] / "donnees" / "gpu_clusters_renouvellement.csv"
df = pd.read_csv(CSV)

# Les lignes sans date ou sans nombre de puces ne peuvent pas être placées sur le graphique
df["date"] = pd.to_datetime(df["First Operational Date"], errors="coerce")
df = df.dropna(subset=["date", "Chip quantity (primary)"])
df["annee"] = df["date"].dt.year

originaux = df[df["Type point"] == "Original"]
renouvellements = df[df["Type point"] == "Renouvellement"]
print(f"Points d'origine affichés        : {len(originaux)}")
print(f"Points de renouvellement affichés : {len(renouvellements)}")

# =====================================================================================
# Modèle récursif sur le nombre total de puces installées par an
# =====================================================================================
derniere_annee_reelle = int(originaux["annee"].max())  # 2025 : au-delà, plus de données
premiere_annee = int(originaux["annee"].min())

# Puces installées par an dans les données réelles (nouveaux datacenters + renouvellements)
nouveaux_reels = originaux.groupby("annee")["Chip quantity (primary)"].sum()
renouv_reels = renouvellements.groupby("annee")["Chip quantity (primary)"].sum()

annees_reelles = range(premiere_annee, derniere_annee_reelle + 1)
total = {a: nouveaux_reels.get(a, 0) + renouv_reels.get(a, 0) for a in annees_reelles}

# Renouvellements à venir, déjà programmés : ceux des datacenters réels (issus du CSV)...
renouv_programmes = {a: renouv_reels.get(a, 0)
                     for a in range(derniere_annee_reelle + 1, ANNEE_FIN + 1)}

predits = {}       # année -> puces des nouveaux datacenters prédits
pentes = {}        # année -> pente du modèle utilisé pour prédire cette année
premier_modele = None

for annee in range(derniere_annee_reelle + 1, ANNEE_FIN + 1):
    # 1) Le modèle est réentraîné sur TOUS les points connus : réels + déjà prédits
    x = np.array(list(total.keys()))
    y = np.array(list(total.values()))
    a, b = np.polyfit(x, y, 1)  # modèle linéaire : puces = a * année + b
    pentes[annee] = a
    if premier_modele is None:
        premier_modele = (a, b)  # modèle appris sur les seules données réelles

    # 2) Prédiction des nouveaux datacenters de l'année
    nouveaux = max(a * annee + b, 0)
    predits[annee] = nouveaux

    # 3) Les puces prédites sont elles aussi renouvelées tous les 5 ans
    #    -> elles s'ajoutent aux années futures (répercussion des points prédits)
    for futur in range(annee + INTERVALLE, ANNEE_FIN + 1, INTERVALLE):
        renouv_programmes[futur] += nouveaux

    # 4) Le total de l'année (nouveaux prédits + renouvellements dus cette année)
    #    devient un point connu, utilisé pour entraîner le modèle de l'année suivante
    total[annee] = nouveaux + renouv_programmes[annee]

a_final, b_final = np.polyfit(list(total.keys()), list(total.values()), 1)

print("\nÉvolution de la pente du modèle (puces supplémentaires par an) :")
for annee in [derniere_annee_reelle + 1, 2030, 2035, 2040, 2045, ANNEE_FIN]:
    print(f"  modèle utilisé pour {annee} : {pentes[annee]:>12,.0f}".replace(",", " "))
print(f"  modèle final (après {ANNEE_FIN})  : {a_final:>12,.0f}".replace(",", " "))
print(f"\nPuces installées prévues en {ANNEE_FIN} : {total[ANNEE_FIN]:,.0f}".replace(",", " "))

# =====================================================================================
# Graphiques
# =====================================================================================
fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(14, 11))

# --- 1) Nuage de points par datacenter ---
# Renouvellements dessinés en premier pour que les points d'origine restent visibles au-dessus
ax1.scatter(renouvellements["date"], renouvellements["Chip quantity (primary)"],
            s=14, alpha=0.4, color="#ff7f0e", label="Renouvellement (tous les 5 ans)")
ax1.scatter(originaux["date"], originaux["Chip quantity (primary)"],
            s=18, alpha=0.8, color="#1f77b4", label="Mise en service d'origine")
fin_reel = originaux["date"].max()
ax1.axvline(fin_reel, color="grey", linestyle="--", linewidth=1)
ax1.text(fin_reel, 1.02, " Projection →", color="grey", transform=ax1.get_xaxis_transform())
# Le nombre de puces va de quelques dizaines à 200 000 -> échelle logarithmique
ax1.set_yscale("log")
ax1.set_xlabel("Date (mise en service ou renouvellement)")
ax1.set_ylabel("Nombre de puces (échelle log)")
ax1.set_title("Datacenters GPU et renouvellement de leurs puces tous les 5 ans", pad=20)
ax1.legend(loc="lower right")
ax1.grid(alpha=0.3, which="both")

# --- 2) Modèle récursif : puces installées par an ---
reel_x = list(annees_reelles)
pred_x = list(predits.keys())
ax2.scatter(reel_x, [total[a] for a in reel_x], color="#1f77b4", s=35,
            label="Données réelles (nouveaux + renouvellements)", zorder=3)
ax2.scatter(pred_x, [total[a] for a in pred_x], color="#2ca02c", s=35,
            label="Points prédits (réintégrés dans le modèle)", zorder=3)

toutes = np.arange(premiere_annee, ANNEE_FIN + 1)
a0, b0 = premier_modele
ax2.plot(toutes, a0 * toutes + b0, color="grey", linestyle="--",
         label=f"Modèle initial (données réelles) : pente {a0 / 1e3:.0f} k puces/an")
ax2.plot(toutes, a_final * toutes + b_final, color="red",
         label=f"Modèle final (réel + prédit) : pente {a_final / 1e3:.0f} k puces/an")

ax2.axvline(derniere_annee_reelle + 0.5, color="grey", linestyle="--", linewidth=1)
ax2.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v / 1e6:.1f} M"))
ax2.set_xticks(range(premiere_annee, ANNEE_FIN + 1, 5))
ax2.set_xlabel("Année")
ax2.set_ylabel("Puces installées dans l'année (millions)")
ax2.set_title("Modèle récursif : chaque prédiction est réintégrée et renouvelée tous les 5 ans")
ax2.legend(loc="upper left")
ax2.grid(alpha=0.3)

fig.tight_layout()
plt.show()
