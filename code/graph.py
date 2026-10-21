import pandas as pd
import matplotlib.pyplot as plt

# Chargement du dataset
df = pd.read_csv('gpu_clusters_filtre.csv')

# Compter le nombre d'occurrences pour chaque pays
country_counts = df['Country'].value_counts()

# Création du graphique en barres
plt.figure(figsize=(10, 6))
country_counts.plot(kind='bar', color='skyblue', edgecolor='black')

# Personnalisation du graphique
plt.title('Répartition des clusters par pays (Fréquences et Mode)', fontsize=14)
plt.xlabel('Pays', fontsize=12)
plt.ylabel("Nombre d'occurrences", fontsize=12)
plt.xticks(rotation=45, ha='right')
plt.tight_layout()

# Affichage du graphique
plt.show()
