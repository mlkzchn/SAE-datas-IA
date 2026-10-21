import pandas as pd

# 1. Charger le fichier CSV d'origine
df = pd.read_csv('gpu_clusters.csv')

# 2. Définir la liste des colonnes à garder
colonnes_a_garder = [
    'Name', 
    'Chip type (primary)', 
    'Chip quantity (primary)', 
    'Country', 
    'Owner', 
    'First Operational Date', 
    'Power Capacity (MW)', 
    'Location', 
    'Energy Efficiency'
]

# 3. Filtrer le DataFrame
df_filtre = df[colonnes_a_garder]

# 4. Exporter vers un nouveau fichier CSV
df_filtre.to_csv('gpu_clusters_filtre.csv', index=False)

# (Optionnel) Ou exporter vers un fichier Excel si vous préférez :
# df_filtre.to_excel('gpu_clusters_filtre.xlsx', index=False)

print("Fichier généré avec succès !")
