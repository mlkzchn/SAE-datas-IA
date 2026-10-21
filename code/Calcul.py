import pandas as pd

# Désactive la notation scientifique pour plus de lisibilité
pd.set_option('display.float_format', lambda x: '%.2f' % x)

# Chargement du dataset
df = pd.read_csv('gpu_clusters_filtre.csv')

print("========================================")
print("       STATISTIQUES DU DATASET          ")
print("========================================\n")

# 1. Chip Type : Mode
print("--- 1. Chip Type (Mode) ---")
print(df['Chip type (primary)'].mode())
print("\n" + "-"*40 + "\n")

# 2. Chip Quantity : Mean, Mode, Quartiles, Écart-type, Variance
cq = df['Chip quantity (primary)']
print("--- 2. Chip Quantity ---")
print(f"Moyenne (Mean)     : {cq.mean():.2f}")
print(f"Mode               :\n{cq.mode()}")
print(f"Q1 (25%)           : {cq.quantile(0.25):.2f}")
print(f"Médiane (50%)      : {cq.median():.2f}")
print(f"Q3 (75%)           : {cq.quantile(0.75):.2f}")
print(f"Écart-type (Std)   : {cq.std():.2f}")
print(f"Variance (Var)     : {cq.var():.2f}")
print("\n" + "-"*40 + "\n")

# 3. Country : Mode
print("--- 3. Country (Mode) ---")
print(df['Country'].mode())
print("\n" + "-"*40 + "\n")

# 4. Owner : Mode
print("--- 4. Owner (Mode) ---")
print(df['Owner'].mode())
print("\n" + "-"*40 + "\n")

# 5. First Operational Date : Moyenne, Médiane
date_col = pd.to_numeric(df['First Operational Date'], errors='coerce')
print("--- 5. First Operational Date ---")
print(f"Moyenne : {date_col.mean():.2f}")
print(f"Médiane : {date_col.median():.2f}")
print("\n" + "-"*40 + "\n")

# 6. Power Capacity : Moyenne, Médiane (avec le nom exact de la colonne)
power_col = pd.to_numeric(df['Power Capacity (MW)'], errors='coerce')
print("--- 6. Power Capacity (MW) ---")
print(f"Moyenne : {power_col.mean():.2f}")
print(f"Médiane : {power_col.median():.2f}")
print("\n" + "-"*40 + "\n")

# 7. Location : Mode
print("--- 7. Location (Mode) ---")
print(df['Location'].mode())
print("\n========================================")
