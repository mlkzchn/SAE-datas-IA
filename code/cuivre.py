"""Le cuivre des supercalculateurs d'IA : puces, construction, et combien de temps tiennent les réserves.

Lancer depuis la racine du dépôt :  python code/cuivre.py
Lit uniquement les fichiers de donnees/ ; écrit les figures dans figures/ et les chiffres dans resultats/cuivre.json.
L'explication complète est dans ANALYSE_CUIVRE.md.

Chaîne de calcul :
  Epoch AI (MW et puces par année)  ->  rythme de croissance, kW par puce
  composition de l'A100 (Falk et al.) x puces de 2024  ->  métaux dans les puces
  MW de 2024 x cuivre par MW (hypothèse 20 t, 8 à 40)  ->  cuivre du bâtiment
  Our World in Data + USGS  ->  production, réserves, croissance de l'extraction et des réserves
  tout ensemble  ->  années avant que l'extraction cumulée dépasse les réserves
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

CU_MW = {"bas": 8, "retenu": 20, "haut": 40}   # t de cuivre par MW de data center : hypothèse (voir donnees/cuivre_par_mw/)
res = {"cuivre_par_mw": CU_MW}

# =====================================================================================
# 1. Epoch AI : MW et puces mis en service, rythme de croissance, puissance par puce
# =====================================================================================
g = pd.read_csv(D / "epoch_gpu_clusters.csv", low_memory=False)
g["date"] = pd.to_datetime(g["First Operational Date"], errors="coerce")
g["mw"] = pd.to_numeric(g["Power Capacity (MW)"], errors="coerce")
g["puces"] = pd.to_numeric(g["Chip quantity (primary)"].astype(str).str.replace(",", ""), errors="coerce")

# MW et puces mis en service chaque année
an = g.dropna(subset=["date"]).groupby(g.date.dt.year).agg(mw=("mw", "sum"), puces=("puces", "sum"))
an.index = an.index.astype(int)
mw24, puces24 = float(an.loc[2024, "mw"]), float(an.loc[2024, "puces"])

# puissance par puce : médiane sur les sites où les deux sont connus
d = g.dropna(subset=["mw", "puces"])
d = d[d.puces > 0]
kw_puce = float((d.mw * 1000 / d.puces).median())

# rythme : régression du log de la puissance cumulée sur le temps (2019-2024), intervalle par bootstrap
c = g.dropna(subset=["date", "mw"]).sort_values("date")
c["cumul"] = c.mw.cumsum()


def croissance(a, b):
    f = c[(c.date >= f"{a}-01-01") & (c.date < f"{b + 1}-01-01")]
    t = (f.date - pd.Timestamp(f"{a}-01-01")).dt.days / 365.25
    pente = np.polyfit(t, np.log(f.cumul), 1)[0]
    return f, t, pente


f, t, b = croissance(2019, 2024)
rng = np.random.default_rng(0)
tirages = []
for _ in range(400):
    i = rng.integers(0, len(f), len(f))
    tirages.append(np.polyfit(t.iloc[i], np.log(f.cumul.iloc[i]), 1)[0])
lo, hi = np.percentile(tirages, [2.5, 97.5])
r_ia = float(np.exp(b) - 1)

robustesse = {}
for a_, b_ in [(2010, 2024), (2013, 2024), (2016, 2024), (2019, 2024), (2022, 2025)]:
    f_, t_, p_ = croissance(a_, b_)
    robustesse[f"{a_}-{b_}"] = {"croissance": round(float(np.exp(p_) - 1), 3),
                                "r2": round(float(np.corrcoef(t_, np.log(f_.cumul))[0, 1] ** 2), 2), "sites": int(len(f_))}
croiss_puces = float(np.exp(np.polyfit(an.loc[2014:2024].index, np.log(an.loc[2014:2024, "puces"]), 1)[0]) - 1)

res["epoch"] = {"supercalculateurs": int(len(g)), "mw_2024": round(mw24), "puces_2024": int(puces24),
                "kw_par_puce_mediane": round(kw_puce, 2), "croissance_puissance_2019_2024": round(r_ia, 3),
                "intervalle_95": [round(float(np.exp(lo) - 1), 3), round(float(np.exp(hi) - 1), 3)],
                "doublement_ans": round(float(np.log(2) / b), 2), "croissance_puces_2014_2024": round(croiss_puces, 3),
                "robustesse": robustesse}
print("1. Epoch AI :", json.dumps(res["epoch"], ensure_ascii=False))

# =====================================================================================
# 2. Les puces : composition mesurée d'une A100 x nombre de puces de 2024
# =====================================================================================
comp = pd.read_csv(D / "composition" / "composition_a100_total.csv").set_index("element").grammes_par_carte
o = pd.read_parquet(D / "owid_minerals.parquet")
monde = o[o.country == "World"].set_index("year")
monde.index = monde.index.astype(int)
u = pd.read_csv(D / "usgs_mcs2026_commodities.csv", encoding="latin-1", low_memory=False)

pd_ligne = u[(u.Commodity == "Palladium") & u.Country.astype(str).str.contains("World") & (u.Year.astype(str) == "2024")]
palladium_t = float(str(pd_ligne.Value.iat[0]).replace(",", "")) / 1000          # kg -> t
METAUX = {"Cu": ("Cuivre", "copper"), "Sn": ("Étain", "tin"), "Ni": ("Nickel", "nickel"), "Ag": ("Argent", "silver"),
          "Au": ("Or", "gold"), "Pd": ("Palladium", None), "Co": ("Cobalt", "cobalt"), "Zn": ("Zinc", "zinc")}
puces = []
for el, (nom, cle) in METAUX.items():
    prod = palladium_t if cle is None else float(monde.loc[2024, f"production_{cle}_mine_tonnes"])
    tonnes = float(comp.get(el, 0)) * puces24 / 1e6                                  # g x puces -> t
    part = tonnes / prod
    an_1pc = 2024 + np.log(.01 / part) / np.log(1 + croiss_puces)                    # année où la part atteindrait 1 %
    puces.append({"metal": nom, "g_par_carte": round(float(comp.get(el, 0)), 3), "tonnes_2024": round(tonnes, 2),
                  "production_mondiale_2024_t": round(prod), "part_production": float(part), "annee_1_pourcent": int(round(an_1pc))})
puces = pd.DataFrame(puces)
res["puces"] = puces.to_dict(orient="records")
print("\n2. Puces de 2024 :")
print(puces.to_string(index=False))

# =====================================================================================
# 3. La construction : cuivre du bâtiment (hypothèse par MW) contre cuivre des cartes
# =====================================================================================
cu_prod24 = float(monde.loc[2024, "production_copper_mine_tonnes"])
cu_cartes_mw = float(comp["Cu"]) / 1e6 * 1000 / kw_puce                              # t de cuivre des cartes par MW
infra = {}
for k, v in CU_MW.items():
    part = v * mw24 / cu_prod24
    infra[k] = {"t_par_mw": v, "tonnes_2024": round(v * mw24), "part_production": float(part),
                "annee_1_pourcent": int(round(2024 + np.log(.01 / part) / np.log(1 + r_ia))),
                "annee_10_pourcent": int(round(2024 + np.log(.10 / part) / np.log(1 + r_ia)))}
res["construction"] = {"cuivre_cartes_t_par_mw": round(cu_cartes_mw, 2),
                       "batiment_sur_cartes": round(CU_MW["retenu"] / cu_cartes_mw, 1), "infra": infra}
print("\n3. Construction :", json.dumps(res["construction"], ensure_ascii=False))

# =====================================================================================
# 4. Combien de temps : réserves de cuivre, avec et sans découvertes
# =====================================================================================
w25 = u[u.Country.astype(str).str.contains("World total", na=False) & (u.Year.astype(str) == "2025")]
cu = w25[w25.Commodity.astype(str).str.fullmatch("Copper", case=False, na=False) | w25["MCS chapter"].astype(str).str.fullmatch("COPPER", na=False)]
P0 = float(str(cu[(cu.Statistics == "Production") & cu.Statistics_detail.astype(str).str.contains("Mine production", na=False)].Value.iat[0]).replace(",", "")) * 1000
R0 = float(str(cu[(cu.Statistics == "Reserves") & cu.Statistics_detail.astype(str).str.fullmatch("Reserves: rounded", na=False)].Value.iat[0]).replace(",", "")) * 1000

p = monde["production_copper_mine_tonnes"].dropna().loc[2000:2024]
g_cu = float(np.exp(np.polyfit(p.index, np.log(p.values), 1)[0]) - 1)              # croissance de l'extraction 2000-2024

h = pd.read_csv(D / "usgs_reserves_historique.csv")
hc = h[h.minerai == "Cuivre"].sort_values("annee_donnees")
h_cu = float(np.exp(np.polyfit(hc.annee_donnees - hc.annee_donnees.iat[0], np.log(hc.reserves), 1)[0]) - 1)  # croissance des réserves
extrait = float(monde["production_copper_mine_tonnes"].loc[hc.annee_donnees.iat[0] + 1:2024].sum())
r1999 = float(hc.reserves.iat[0]) * 1000


def annees_cuivre(r_dc, h_res, cu_mw):
    """Années avant que l'extraction cumulée dépasse les réserves.
    Extraction de l'année n = reste du monde x (1 + g_cu)^n  +  data centers x (1 + r_dc)^n
    Réserves de l'année n   = R0 x (1 + h_res)^n"""
    dc0 = mw24 * cu_mw
    cumul = 0.0
    for n in range(1, 301):
        cumul += (P0 - dc0) * (1 + g_cu) ** n + dc0 * (1 + r_dc) ** n
        if cumul >= R0 * (1 + h_res) ** n:
            return n
    return None


SCEN = [("sans l'IA", 0.0), ("+15 %/an", .15), ("+30 %/an", .30), (f"+{r_ia:.0%}/an (rythme Epoch AI)", r_ia)]
scen = [{"croissance_ia": nom, "taux": round(r, 3),
         "reserves_figees": annees_cuivre(r, 0, CU_MW["retenu"]),
         "avec_decouvertes": annees_cuivre(r, h_cu, CU_MW["retenu"]),
         "avec_decouvertes_8t": annees_cuivre(r, h_cu, CU_MW["bas"]),
         "avec_decouvertes_40t": annees_cuivre(r, h_cu, CU_MW["haut"])} for nom, r in SCEN]
res["reserves"] = {"production_2025_t": P0, "reserves_t": R0, "annees_rythme_constant": round(R0 / P0, 1),
                   "croissance_extraction_2000_2024": round(g_cu, 4), "croissance_reserves_2000_2025": round(h_cu, 4),
                   "extrait_2000_2024_sur_reserves_1999": round(extrait / r1999, 2), "scenarios": scen}
print("\n4. Réserves :", {k: v for k, v in res["reserves"].items() if k != "scenarios"})
print(pd.DataFrame(scen).to_string(index=False))

# =====================================================================================
# Figures
# =====================================================================================
# A. rythme
fig, ax = plt.subplots(figsize=(8, 4))
ax.plot(c.date, c.cumul, color="#2a6fdb", lw=1.5, label="puissance cumulée (Epoch AI)")
ax.plot(f.date, np.exp(np.polyfit(t, np.log(f.cumul), 1)[1] + b * t), color="black", ls="--",
        label=f"tendance 2019-2024 : +{r_ia:.0%} par an")
ax.set(yscale="log", ylabel="MW cumulés (échelle log)", title="Puissance des supercalculateurs d'IA")
ax.legend(fontsize=8)
fig.tight_layout(); fig.savefig(F / "cuivre_1_rythme.png"); plt.close(fig)

# B. puces -> MW
fig, ax = plt.subplots(figsize=(7, 4))
ax.scatter(d.puces, d.mw, s=12, alpha=.6, color="#2a6fdb")
xx = np.linspace(0, d.puces.max(), 50)
ax.plot(xx, xx * kw_puce / 1000, color="black", ls="--", label=f"médiane : {kw_puce:.2f} kW par puce")
ax.set(xlabel="nombre de puces", ylabel="puissance (MW)", title="Puces et puissance (Epoch AI)")
ax.legend(fontsize=8)
fig.tight_layout(); fig.savefig(F / "cuivre_2_puces_mw.png"); plt.close(fig)

# C. composition de l'A100
fig, ax = plt.subplots(figsize=(8, 4))
x = puces.sort_values("g_par_carte")
ax.barh(x.metal, x.g_par_carte, color="#c27a2a")
for i, v in enumerate(x.g_par_carte):
    ax.text(v, i, f" {v:.2f} g" if v < 100 else f" {v:,.0f} g".replace(",", " "), va="center", fontsize=8.5)
ax.set(xscale="log", xlim=(.005, 20000), xlabel="grammes par carte (échelle log)",
       title="Ce que contient une carte NVIDIA A100 (mesuré, Falk et al. 2025)")
fig.tight_layout(); fig.savefig(F / "cuivre_3_composition_a100.png"); plt.close(fig)

# D. part de la production mondiale
fig, ax = plt.subplots(figsize=(8, 4.2))
x = puces.sort_values("part_production")
noms = list(x.metal) + ["Cuivre (bâtiment)"]
vals = list(x.part_production * 100) + [infra["retenu"]["part_production"] * 100]
ax.barh(noms, vals, color=["#c27a2a"] * len(x) + ["#2a6fdb"])
for i, v in enumerate(vals):
    ax.text(v, i, " < 0,0001 %" if v < 1e-4 else f" {v:.4f} %".replace(".", ","), va="center", fontsize=8)
ax.set(xscale="log", xlim=(1e-7, 1), xlabel="% de la production mondiale 2024 (échelle log)",
       title="Part de la production mondiale demandée par les supercalculateurs de 2024")
fig.tight_layout(); fig.savefig(F / "cuivre_4_part_production.png"); plt.close(fig)

# E. cartes contre bâtiment, puis projection de la part
fig, axs = plt.subplots(1, 2, figsize=(12, 4.2), gridspec_kw={"width_ratios": [1, 1.6]})
ax = axs[0]
ax.bar(["dans les cartes\n(mesuré)", f"dans le bâtiment\n(hypothèse {CU_MW['bas']} à {CU_MW['haut']} t)"],
       [cu_cartes_mw, CU_MW["retenu"]], color=["#c27a2a", "#2a6fdb"],
       yerr=[[0, CU_MW["retenu"] - CU_MW["bas"]], [0, CU_MW["haut"] - CU_MW["retenu"]]], capsize=6)
ax.text(0, cu_cartes_mw, f"{cu_cartes_mw:.1f} t", ha="center", va="bottom")
ax.set(ylabel="tonnes de cuivre par MW", title="Un MW de supercalculateur d'IA")
ax = axs[1]
ans = np.arange(2024, 2041)
for kk, ls in [("bas", ":"), ("retenu", "-"), ("haut", "--")]:
    ax.plot(ans, infra[kk]["part_production"] * (1 + r_ia) ** (ans - 2024) * 100, color="#2a6fdb", ls=ls,
            lw=2 if kk == "retenu" else 1, label=f"{CU_MW[kk]} t par MW")
ax.axhline(100, color="black", lw=.8, ls="--")
ax.set(yscale="log", ylim=(.02, 400), xlabel="année", ylabel="% de la production mondiale de cuivre de 2024",
       title=f"Si les supercalculateurs grandissent de {r_ia:.0%} par an")
ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:g} %"))
ax.legend(fontsize=8)
fig.tight_layout(); fig.savefig(F / "cuivre_5_construction.png"); plt.close(fig)

# F. années de réserves selon la croissance de l'IA
fig, ax = plt.subplots(figsize=(8.5, 4))
s = pd.DataFrame(scen)
y = np.arange(len(s))[::-1]
H = 120
for dy, col, nom, coul in [(.18, "reserves_figees", "réserves connues aujourd'hui", "#9aa4ad"),
                           (-.18, "avec_decouvertes", f"avec découvertes (+{h_cu:.1%}/an, comme depuis 2000)", "#2a6fdb")]:
    v = s[col].astype(float)
    ax.barh(y + dy, v.fillna(H).clip(upper=H), height=.34, color=coul, label=nom)
    for yi, val in zip(y + dy, v):
        ax.text(min(val, H) if pd.notna(val) else H, yi, f" {val:.0f} ans" if pd.notna(val) else " plus de 300 ans",
                va="center", fontsize=8.5)
ax.set_yticks(y)
ax.set_yticklabels(["IA : " + n for n in s.croissance_ia])
ax.set(xlim=(0, H + 30), xlabel="années avant que l'extraction cumulée dépasse les réserves",
       title=f"Réserves de cuivre selon la croissance des data centers d'IA ({CU_MW['retenu']} t par MW)")
ax.legend(fontsize=8, loc="lower right")
fig.tight_layout(); fig.savefig(F / "cuivre_6_reserves.png"); plt.close(fig)

(R / "cuivre.json").write_text(json.dumps(res, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
print("\nFigures dans figures/, chiffres dans resultats/cuivre.json")
