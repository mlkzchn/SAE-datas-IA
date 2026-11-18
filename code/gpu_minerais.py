"""Les minerais des GPU : part de la production mondiale, rythme des puces, et combien de temps tiennent les réserves.

Lancer depuis la racine du dépôt :  python code/gpu_minerais.py
Lit uniquement donnees/ ; écrit les figures dans figures/ (gpu_*.png) et les chiffres dans resultats/gpu_minerais.json.
Explication complète dans ANALYSE_GPU_MINERAIS.md.

Chaîne de calcul :
  Epoch AI : puces mises en service par année  ->  rythme des puces (+60 %/an), robustesse selon la période
  composition mesurée d'une A100 (Falk et al.) x puces de 2024  ->  tonnes de chaque métal
  / production mondiale (Our World in Data, USGS)  ->  part, et année où elle atteindrait 1 %, 10 %, 100 %
  + réserves (USGS 2026) et leur évolution (éditions USGS 2000-2025)  ->  années avant épuisement, selon le rythme des GPU
"""
import json
from pathlib import Path

import matplotlib
import matplotlib.ticker
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt

RACINE = Path(__file__).resolve().parent.parent
D, F, R = RACINE / "donnees", RACINE / "figures", RACINE / "resultats"
F.mkdir(exist_ok=True)
R.mkdir(exist_ok=True)
plt.rcParams.update({"figure.dpi": 130, "font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.alpha": .25})
res = {}

# =====================================================================================
# 1. Epoch AI : puces mises en service par année, rythme et robustesse
# =====================================================================================
g = pd.read_csv(D / "epoch_gpu_clusters.csv", low_memory=False)
g["date"] = pd.to_datetime(g["First Operational Date"], errors="coerce")
g["puces"] = pd.to_numeric(g["Chip quantity (primary)"].astype(str).str.replace(",", ""), errors="coerce")
an = g.dropna(subset=["date", "puces"]).groupby(g.date.dt.year).puces.sum()
an.index = an.index.astype(int)
puces24 = float(an.loc[2024])


def taux(serie):
    """Croissance annuelle par régression du logarithme sur le temps."""
    s = serie[serie > 0]
    return float(np.exp(np.polyfit(s.index, np.log(s.values), 1)[0]) - 1), \
        float(np.corrcoef(s.index, np.log(s.values))[0, 1] ** 2)


r_puces, r2 = taux(an.loc[2014:2024])
robustesse = {}
for a, b in [(2012, 2024), (2014, 2024), (2016, 2024), (2018, 2024), (2020, 2024)]:
    t_, r2_ = taux(an.loc[a:b])
    robustesse[f"{a}-{b}"] = {"croissance": round(t_, 3), "r2": round(r2_, 2)}
# contrôle : croissance du nombre cumulé de puces
cum = an.cumsum()
t_cum, r2_cum = taux(cum.loc[2016:2024])
res["epoch"] = {"supercalculateurs": int(len(g)), "puces_2024": int(puces24), "croissance_puces_2014_2024": round(r_puces, 3),
                "r2": round(r2, 2), "robustesse": robustesse, "controle_cumul_2016_2024": round(t_cum, 3)}
print("1. Rythme des puces :", json.dumps(res["epoch"], ensure_ascii=False))

# =====================================================================================
# 2. Composition de l'A100 x puces de 2024, comparée à la production mondiale
# =====================================================================================
comp = pd.read_csv(D / "composition" / "composition_a100_total.csv").set_index("element").grammes_par_carte
o = pd.read_parquet(D / "owid_minerals.parquet")
monde = o[o.country == "World"].set_index("year")
monde.index = monde.index.astype(int)
u = pd.read_csv(D / "usgs_mcs2026_commodities.csv", encoding="latin-1", low_memory=False)
u = u[u.Country.astype(str).str.contains("World", na=False)]
hist = pd.read_csv(D / "usgs_reserves_historique.csv")

UNITE = {"thousand metric tons": 1000, "metric tons": 1, "kilograms": .001}
# élément : (nom, colonne Our World in Data, matière USGS, détail de production USGS, nom dans usgs_reserves_historique)
METAUX = {
    "Cu": ("Cuivre", "production_copper_mine_tonnes", "Copper", "Mine production: rounded", "Cuivre"),
    "Sn": ("Étain", "production_tin_mine_tonnes", "Tin", "Mine production: rounded", "Étain"),
    "Ni": ("Nickel", "production_nickel_mine_tonnes", "Nickel", "Mine production: rounded", "Nickel"),
    "Zn": ("Zinc", "production_zinc_mine_tonnes", "Zinc", "Mine production: rounded", "Zinc"),
    "Pb": ("Plomb", "production_lead_mine_tonnes", "Lead", "Mine production: rounded", "Plomb"),
    "Ag": ("Argent", "production_silver_mine_tonnes", "Silver", "Mine production: rounded", "Argent"),
    "Pd": ("Palladium", "production_platinum_group_metals_mine__palladium_tonnes", "Palladium",
           "Mine production: Palladium, rounded", None),
    "Sb": ("Antimoine", "production_antimony_mine_tonnes", "Antimony", "Mine production: rounded", None),
    "Au": ("Or", "production_gold_mine_tonnes", "Gold", "Mine production: rounded", "Or"),
    "Co": ("Cobalt", "production_cobalt_mine_tonnes", "Cobalt", "Mine production: rounded", "Cobalt"),
}


def usgs(matiere, stat, detail, annee):
    x = u[(u.Commodity == matiere) & (u.Statistics == stat) & (u.Statistics_detail == detail) & (u.Year.astype(str) == str(annee))]
    v = str(x.Value.iat[0])
    return float(v.replace(",", "").replace(">", "")) * UNITE[x.Unit.iat[0]], v.startswith(">")


lignes = []
for el, (nom, col, mat, det, nom_hist) in METAUX.items():
    grammes = float(comp.get(el, 0))
    tonnes = grammes * puces24 / 1e6
    prod24, _ = usgs(mat, "Production", det, 2024)
    part = tonnes / prod24
    annee = {f"annee_{int(p * 100)}_pourcent": int(round(2024 + np.log(p / part) / np.log(1 + r_puces))) for p in (.01, .10, 1.0)}
    # réserves 2025 (le palladium n'a pas de réserves séparées : on prend tous les platinoïdes, borne haute)
    if el == "Pd":
        reserves, au_moins = usgs("Platinum-Group Metals", "Reserves", "PGM reserves: rounded", 2025)
    else:
        reserves, au_moins = usgs(mat, "Reserves", "Reserves: rounded", 2025)
    prod25, _ = usgs(mat, "Production", det, 2025)
    # croissance de l'extraction 2000-2024 (palladium : seulement 2020-2024 dans Our World in Data)
    p = monde[col].dropna()
    p = p.loc[2000:2024]
    g_ext, _ = taux(p)
    # croissance des réserves annoncées (six éditions USGS), si disponible
    h_res = None
    if nom_hist:
        hc = hist[hist.minerai == nom_hist].sort_values("annee_donnees")
        h_res = float(np.exp(np.polyfit(hc.annee_donnees - hc.annee_donnees.iat[0], np.log(hc.reserves), 1)[0]) - 1)
    lignes.append({"element": el, "metal": nom, "g_par_carte": round(grammes, 4), "tonnes_puces_2024": round(tonnes, 3),
                   "production_2024_t": prod24, "part_production_2024": part, **annee,
                   "production_2025_t": prod25, "reserves_t": reserves, "reserves_au_moins": au_moins,
                   "annees_rythme_constant": round(reserves / prod25), "croissance_extraction": round(g_ext, 4),
                   "annees_extraction": f"{p.index.min()}-{p.index.max()}",
                   "croissance_reserves": None if h_res is None else round(h_res, 4), "tonnes_gpu_0": tonnes})
m = pd.DataFrame(lignes).sort_values("part_production_2024", ascending=False)
print("\n2. Parts de la production mondiale (puces de 2024) :")
print(m[["metal", "g_par_carte", "tonnes_puces_2024", "part_production_2024", "annee_1_pourcent", "annee_10_pourcent",
         "annee_100_pourcent"]].to_string(index=False))

# =====================================================================================
# 3. Modèle d'épuisement par métal, selon le rythme des GPU
# =====================================================================================


def annees_epuisement(P0, R0, gpu0, g_ext, r_gpu, h_res=0.0, horizon=300):
    """Première année n où l'extraction cumulée dépasse les réserves.
    extraction(n) = (P0 - gpu0) x (1 + g_ext)^n   [reste du monde]
                  +  gpu0 x (1 + r_gpu)^n         [GPU d'IA]
    réserves(n)   = R0 x (1 + h_res)^n"""
    cumul = 0.0
    for n in range(1, horizon + 1):
        cumul += (P0 - gpu0) * (1 + g_ext) ** n + gpu0 * (1 + r_gpu) ** n
        if cumul >= R0 * (1 + h_res) ** n:
            return n
    return None


SCEN = {"sans GPU": 0.0, "+15 %/an": .15, "+30 %/an": .30, f"+{r_puces:.0%}/an (rythme Epoch AI)": r_puces}
modele = []
for _, x in m.iterrows():
    for nom_s, r in SCEN.items():
        modele.append({"metal": x.metal, "scenario": nom_s, "taux_gpu": round(r, 3),
                       "reserves_figees": annees_epuisement(x.production_2025_t, x.reserves_t, x.tonnes_gpu_0, x.croissance_extraction, r),
                       "avec_decouvertes": None if x.croissance_reserves is None else
                       annees_epuisement(x.production_2025_t, x.reserves_t, x.tonnes_gpu_0, x.croissance_extraction, r, x.croissance_reserves)})
modele = pd.DataFrame(modele)
print("\n3. Années avant que l'extraction cumulée dépasse les réserves :")
tab_f = modele.pivot(index="metal", columns="scenario", values="reserves_figees")[list(SCEN)]
tab_d = modele.pivot(index="metal", columns="scenario", values="avec_decouvertes")[list(SCEN)]
print("Réserves figées :\n", tab_f.to_string())
print("Avec découvertes :\n", tab_d.to_string())

res["metaux"] = m.drop(columns="tonnes_gpu_0").to_dict(orient="records")
res["modele"] = modele.to_dict(orient="records")

# =====================================================================================
# Figures
# =====================================================================================
# A. rythme des puces
fig, ax = plt.subplots(figsize=(8, 4))
x = an.loc[2010:2024]
ax.bar(x.index, x.values, color="#2a6fdb")
tt = np.arange(2014, 2025)
b, a0 = np.polyfit(an.loc[2014:2024].index, np.log(an.loc[2014:2024].values), 1)
ax.plot(tt, np.exp(a0 + b * tt), color="black", ls="--", label=f"tendance 2014-2024 : +{r_puces:.0%} par an")
ax.set(yscale="log", ylabel="puces mises en service (échelle log)", title="Puces des supercalculateurs d'IA (Epoch AI)")
ax.legend(fontsize=8)
fig.tight_layout(); fig.savefig(F / "gpu_1_rythme_puces.png"); plt.close(fig)

# B. part de la production mondiale et projection
fig, axs = plt.subplots(1, 2, figsize=(13, 4.4), gridspec_kw={"width_ratios": [1, 1.4]})
ax = axs[0]
x = m.sort_values("part_production_2024")
ax.barh(x.metal, x.part_production_2024 * 100, color="#c27a2a")
for i, v in enumerate(x.part_production_2024 * 100):
    ax.text(v, i, " < 0,0001 %" if v < 1e-4 else f" {v:.4f} %".replace(".", ","), va="center", fontsize=8)
ax.set(xscale="log", xlim=(1e-7, 1), xlabel="% de la production mondiale 2024 (échelle log)", title="Ce que les puces de 2024 ont demandé")
ax = axs[1]
ans = np.arange(2024, 2051)
for _, r_ in m.head(6).iterrows():
    ax.plot(ans, np.minimum(r_.part_production_2024 * (1 + r_puces) ** (ans - 2024) * 100, 1e4), lw=1.6, label=r_.metal)
ax.axhline(100, color="black", lw=.8, ls="--"); ax.text(2024.5, 130, "toute la production mondiale de 2024", fontsize=8)
ax.axhline(1, color="grey", lw=.6, ls=":")
ax.set(yscale="log", ylim=(1e-3, 1e3), xlabel="année", ylabel="% de la production mondiale de 2024",
       title=f"Si les puces continuent de +{r_puces:.0%} par an")
ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:g} %"))
ax.legend(fontsize=8, ncol=2)
fig.tight_layout(); fig.savefig(F / "gpu_2_part_production.png"); plt.close(fig)

# C. années de réserves selon le rythme des GPU (réserves figées)
fig, axs = plt.subplots(1, 2, figsize=(13, 4.6), sharey=True)
sans_decouv = set(m.loc[m.croissance_reserves.isna(), "metal"])
ordre = tab_f[list(SCEN)[-1]].astype(float).sort_values(ascending=False).index
y = np.arange(len(ordre))
for ax, tab, titre in [(axs[0], tab_f, "Réserves connues aujourd'hui"), (axs[1], tab_d, "Avec découvertes (tendance 2000-2025)")]:
    for k, (nom_s, coul) in enumerate(zip(SCEN, ["#9aa4ad", "#8fb6f0", "#4f8ee6", "#1c4fa3"])):
        v = tab.loc[ordre, nom_s].astype(float)
        manque = np.array([mt in sans_decouv for mt in ordre]) if tab is tab_d else np.zeros(len(ordre), bool)
        v = v.fillna(300)              # pas d'épuisement en 300 ans
        v[manque] = 0                  # pas de donnée sur les découvertes : pas de barre
        ax.barh(y + (k - 1.5) * .2, v.clip(upper=300), height=.2, color=coul, label=nom_s)
    if tab is tab_d:
        for yi, mt in zip(y, ordre):
            if mt in sans_decouv:
                ax.text(5, yi, "pas de donnée sur les découvertes", va="center", fontsize=8, color="#555")
    ax.set_yticks(y); ax.set_yticklabels(ordre)
    ax.set(xlim=(0, 310), xlabel="années avant épuisement (barre à 300 = plus de 300 ans)", title=titre)
axs[0].legend(fontsize=8, title="croissance des GPU", title_fontsize=8, loc="upper right")
fig.tight_layout(); fig.savefig(F / "gpu_3_epuisement.png"); plt.close(fig)

(R / "gpu_minerais.json").write_text(json.dumps(res, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
print("\nFigures dans figures/gpu_*.png, chiffres dans resultats/gpu_minerais.json")
