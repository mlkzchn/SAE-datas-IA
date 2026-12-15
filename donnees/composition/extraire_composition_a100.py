"""Extrait la composition élémentaire mesurée de la carte NVIDIA A100 (Falk et al., 2025, données CC BY-SA 4.0).

Source : github.com/sophia-falk/more-than-carbon, data/excel_files/A100_LCA_documentation.xlsm, feuille « UPR table and
diagram » : analyse chimique (ICP-OES) de chaque groupe de composants après démontage. Écrit composition_a100.csv
(une ligne par groupe et par élément) et composition_a100_total.csv (grammes par carte, tous groupes).
"""
import re
from pathlib import Path

import openpyxl
import pandas as pd

# Le fichier Excel est à côté du script.
ICI = Path(__file__).parent
ws = openpyxl.load_workbook(ICI / "A100_LCA_documentation.xlsm", read_only=True, data_only=True)["UPR table and diagram"]
lignes = list(ws.iter_rows(values_only=True))
# Un symbole chimique : une majuscule, suivie ou non d'une minuscule (Cu, Pd, N...).
ELEMENT = re.compile(r"^[A-Z][a-z]?$")
# Titres des groupes de composants, écrits de plusieurs façons dans la feuille.
GROUPES = ("Aloo 1", "Aloo 2", "Pop", "POP", "Main Di", "Main DI", "MainDie", "Main Die")

# La feuille enchaîne des tableaux : titre du groupe, ligne d'en-tête, une ligne par élément, puis « Total mass ».
# On la lit ligne par ligne en retenant le groupe en cours et la position des colonnes utiles.
out, groupe, cols = [], None, None
for row in lignes:
    cel = [c for c in row if c is not None]
    # Titre d'un groupe : une seule cellule remplie -> nouveau groupe, colonnes encore inconnues.
    if len(cel) == 1 and isinstance(cel[0], str) and cel[0].strip() in GROUPES:
        groupe, cols = cel[0].strip(), None
        continue
    # Ligne d'en-tête : on note où sont l'élément, la concentration et la masse.
    if groupe and row and "Element" in [str(c).strip() if c is not None else "" for c in row]:
        tete = [str(c).strip() if c is not None else "" for c in row]
        cols = {"element": tete.index("Element"), "pct": tete.index("Concentration (%wt)"),
                "masse": next(k for k, h in enumerate(tete) if h.startswith("Mass within the product"))}
        continue
    # Ligne de données : on garde les éléments chimiques qui ont une masse ; « Total mass » ferme le groupe.
    if groupe and cols:
        el = row[cols["element"]]
        if isinstance(el, str) and ELEMENT.match(el.strip()):
            m = row[cols["masse"]]
            if isinstance(m, (int, float)):
                out.append({"groupe": groupe, "element": el.strip(), "concentration_pct": row[cols["pct"]],
                            "masse_g": float(m)})
        elif isinstance(el, str) and el.startswith("Total mass"):
            groupe, cols = None, None
d = pd.DataFrame(out)
d.to_csv(ICI / "composition_a100.csv", index=False)
# Total par élément pour une carte entière (somme de tous les groupes), du plus lourd au plus léger.
tot = d.groupby("element").masse_g.sum().sort_values(ascending=False).rename("grammes_par_carte").reset_index()
tot.to_csv(ICI / "composition_a100_total.csv", index=False)
print(d.groupby("groupe").masse_g.sum().round(1).to_dict())
print(tot.head(20).round(3).to_string(index=False))
