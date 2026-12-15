"""Extrait du gros fichier de l'EIA (eia/INTL.txt, 129 Mo) les seules séries mondiales utiles, dans eia_extrait.csv."""
import csv
import json
from pathlib import Path

ICI = Path(__file__).parent
# Séries gardées (« nom|unité » dans le fichier de l'EIA) -> (ressource, indicateur, unité en français).
SERIES = {
    "Coal production, World, Annual|1000 metric tons": ("charbon", "production", "milliers de t"),
    "Coal production, World, Annual|terajoules": ("charbon", "production", "TJ"),
    "Coal reserves, World, Annual|million short tons": ("charbon", "réserves", "millions de short tons"),
    "Coal fossil fuel, World, Annual|billion kilowatthours": ("charbon", "électricité produite", "TWh"),
    "Dry natural gas production, World, Annual|billion cubic meters": ("gaz", "production", "milliards de m3"),
    "Dry natural gas production, World, Annual|terajoules": ("gaz", "production", "TJ"),
    "Nuclear electricity net generation, World, Annual|billion kilowatthours": ("uranium", "électricité nucléaire", "TWh"),
    "Electricity net generation, World, Annual|billion kilowatthours": ("électricité", "production totale", "TWh"),
}
# Le fichier contient une série JSON par ligne. On écarte vite les séries non mondiales
# (test sur le texte, avant de décoder le JSON) : le fichier fait 129 Mo.
lignes = []
for ligne in open(ICI / "eia" / "INTL.txt", encoding="utf-8"):
    if ", World, Annual" not in ligne:
        continue
    d = json.loads(ligne)
    cle = d["name"] + "|" + d["units"]
    if cle in SERIES:
        res, ind, unite = SERIES[cle]
        # d["data"] = [[année, valeur], ...] ; les valeurs manquantes sont du texte (« NA », « -- ») et sont ignorées.
        lignes += [(res, ind, int(a), v, unite, d["series_id"]) for a, v in d["data"] if isinstance(v, (int, float))]
with open(ICI / "eia_extrait.csv", "w", newline="", encoding="utf-8") as f:
    w = csv.writer(f)
    w.writerow(["ressource", "indicateur", "annee", "valeur", "unite", "serie_eia"])
    w.writerows(sorted(lignes))
print(len(lignes), "valeurs écrites dans eia_extrait.csv")
