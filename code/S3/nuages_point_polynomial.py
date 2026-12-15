"""Même nuage de points que nuages_point.py, avec une tendance polynomiale au lieu d'une droite.

Lancer :  python code/S3/nuages_point_polynomial.py
Lit donnees/gpu_clusters_filtre.csv.
"""
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

# Degré du polynôme (2 = parabole, 3 = cubique, ...)
DEGRE = 3

# Chemin du CSV relatif à ce fichier (fonctionne quel que soit le dossier de lancement)
CSV = Path(__file__).resolve().parents[2] / "donnees" / "gpu_clusters_filtre.csv"
df = pd.read_csv(CSV)

NOMS_MOIS = ["Janvier", "Février", "Mars", "Avril", "Mai", "Juin",
             "Juillet", "Août", "Septembre", "Octobre", "Novembre", "Décembre"]

# Dates au format ISO "AAAA-MM-JJ" -> chaque date est rangée dans sa classe "mois + année"
dates = pd.to_datetime(df["First Operational Date"], errors="coerce").dropna()
mois = dates.dt.to_period("M")

# Classes dans l'ordre chronologique (Janvier 2020, Février 2020, ..., Janvier 2021, ...)
# Toutes les classes sont gardées : une classe sans cluster vaut 0
classes = pd.period_range(mois.min(), mois.max(), freq="M")
occurrences = mois.value_counts().reindex(classes, fill_value=0)

labels = [f"{NOMS_MOIS[p.month - 1]} {p.year}" for p in classes]
print(pd.Series(occurrences.to_numpy(), index=labels).to_string())

y_tout = occurrences.to_numpy()
t_tout = np.arange(len(classes))  # nombre de mois écoulés depuis la première classe

# --- Détection des valeurs aberrantes (méthode de l'écart interquartile sur les résidus) ---
# 1) Premier modèle sur toutes les classes, pour connaître la tendance
# 2) Résidu = écart entre la valeur réelle et la tendance
# 3) Une classe est aberrante si son résidu sort de [Q1 - 1.5*IQR ; Q3 + 1.5*IQR]
# On travaille sur les résidus (et pas sur les valeurs brutes) pour ne pas supprimer
# les classes récentes qui sont élevées simplement parce que la tendance augmente.
residus = y_tout - np.polynomial.Polynomial.fit(t_tout, y_tout, DEGRE)(t_tout)
q1, q3 = np.percentile(residus, [25, 75])
iqr = q3 - q1
garde = (residus >= q1 - 1.5 * iqr) & (residus <= q3 + 1.5 * iqr)

print(f"\nValeurs aberrantes retirées ({(~garde).sum()} classe(s)) :")
for i in np.where(~garde)[0]:
    print(f"  {labels[i]} : {y_tout[i]}")

t, y = t_tout[garde], y_tout[garde]

# Modèle polynomial final, sans les valeurs aberrantes :
# nombre d'occurrences = c_n * t^n + ... + c_1 * t + c_0
modele = np.polynomial.Polynomial.fit(t, y, DEGRE)
y_pred = modele(t)
r2 = 1 - np.sum((y - y_pred) ** 2) / np.sum((y - y.mean()) ** 2)

coefs = modele.convert().coef  # coefficients de t^0, t^1, ..., t^n
termes = " + ".join(f"{c:.6g} * t^{i}" for i, c in reversed(list(enumerate(coefs))))
print(f"\nModèle polynomial (degré {DEGRE}) : y = {termes}")
print(f"R² = {r2:.3f}")

# Un seul point par classe = nombre d'occurrences de cette classe
plt.figure(figsize=(max(12, len(classes) * 0.18), 6))
plt.scatter(t, y, s=25, alpha=0.8, label="Occurrences")
plt.plot(t_tout, modele(t_tout), color="red", linewidth=1.5,
         label=f"Modèle polynomial degré {DEGRE} (R² = {r2:.2f})")
plt.legend()
plt.xticks(t_tout, labels, rotation=90, fontsize=6)  # l'axe garde toutes les classes
plt.xlim(-1, len(classes))
plt.xlabel("Classe (mois de mise en service)")
plt.ylabel("Nombre d'occurrences")
plt.title("Nombre de clusters GPU par classe mensuelle")
plt.grid(axis="y", alpha=0.3)
plt.tight_layout()
plt.show()
