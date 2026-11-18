"""Les minerais des GPU : part de la production mondiale, parc de puces avec renouvellement, et années de réserves.

Lancer depuis la racine du dépôt :  python code/gpu_minerais.py
Lit uniquement donnees/ ; écrit les figures dans figures/ (gpu_*.png) et les chiffres dans resultats/gpu_minerais.json.
Explication complète dans ANALYSE_GPU_MINERAIS.md.

Chaîne de calcul :
  Epoch AI, ventes de puces d'IA (2022-2025)        ->  nombre de puces produites chaque année (point de départ)
  Epoch AI, supercalculateurs (2014-2024)           ->  rythme de croissance sur 10 ans (+60 %/an), robustesse
  durée de vie des puces (Epoch AI : 5 ans, testé 3 et 9)  ->  parc en service et puces à remplacer
  composition mesurée d'une A100 (Falk et al.)      ->  métaux par puce
  USGS, Our World in Data                           ->  production, réserves, croissance de l'extraction et des réserves
  tout ensemble  ->  part de la production mondiale et années avant épuisement, selon le rythme et la durée de vie
"""
import json
import math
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

DUREES = [3, 5, 9]          # durée de vie moyenne des puces (ans) : 5 retenu par Epoch AI, 3 et 9 testés
DUREE = 5
ECART_TYPE = 1.5            # écart-type de la durée de vie (Epoch AI)
DEBUT_PARC = 2005           # première année reconstituée du parc


def taux(serie):
    """Croissance annuelle par régression du logarithme sur le temps, et R²."""
    s = serie[serie > 0]
    x = np.asarray(s.index, float)
    return float(np.exp(np.polyfit(x, np.log(s.values), 1)[0]) - 1), float(np.corrcoef(x, np.log(s.values))[0, 1] ** 2)


# =====================================================================================
# 1. Combien de puces : ventes (point de départ) et supercalculateurs (rythme sur 10 ans)
# =====================================================================================
v = pd.read_csv(D / "epoch_ventes_puces" / "ai_chip_sales_timelines_by_chip.csv")
v["an"] = pd.to_datetime(v["Start date"]).dt.year
for col in ["Number of Units", "Number of Units (5th percentile)", "Number of Units (95th percentile)"]:
    v[col] = pd.to_numeric(v[col], errors="coerce")
ventes_tout = v.groupby("an")[["Number of Units", "Number of Units (5th percentile)", "Number of Units (95th percentile)"]].sum()
ventes = ventes_tout.loc[2022:2025, "Number of Units"]                 # 2026 incomplet (données jusqu'à septembre)
nvidia = v[v["Chip manufacturer"] == "Nvidia"].groupby("an")["Number of Units"].sum().loc[2022:2025]
par_marque = v[v.an <= 2025].groupby(["an", "Chip manufacturer"])["Number of Units"].sum().unstack().fillna(0)

g = pd.read_csv(D / "epoch_gpu_clusters.csv", low_memory=False)
g["annee"] = pd.to_datetime(g["First Operational Date"], errors="coerce").dt.year
g["puces"] = pd.to_numeric(g["Chip quantity (primary)"].astype(str).str.replace(",", ""), errors="coerce")
clusters = g.dropna(subset=["annee", "puces"]).groupby("annee").puces.sum()
clusters.index = clusters.index.astype(int)

r_puces, r2 = taux(clusters.loc[2014:2024])
robustesse = {f"{a}-{b}": dict(zip(["croissance", "r2"], [round(x, 3) for x in taux(clusters.loc[a:b])]))
              for a, b in [(2012, 2024), (2014, 2024), (2016, 2024), (2018, 2024), (2020, 2024)]}
r_ventes, _ = taux(ventes)
r_nvidia, _ = taux(nvidia)
res["puces"] = {
    "ventes_par_an": {int(k): int(x) for k, x in ventes.items()},
    "ventes_2024_intervalle_90": [int(ventes_tout.loc[2024, "Number of Units (5th percentile)"]),
                                  int(ventes_tout.loc[2024, "Number of Units (95th percentile)"])],
    "ventes_par_marque": {int(k): {m: int(x) for m, x in row.items() if x} for k, row in par_marque.iterrows()},
    "supercalculateurs_puces_2024": int(clusters.loc[2024]),
    "rapport_ventes_sur_supercalculateurs_2024": round(float(ventes.loc[2024] / clusters.loc[2024]), 1),
    "croissance_supercalculateurs_2014_2024": round(r_puces, 3), "r2": round(r2, 2), "robustesse": robustesse,
    "controle_croissance_ventes_2022_2025": round(r_ventes, 3), "controle_croissance_nvidia_2022_2025": round(r_nvidia, 3),
    "controle_ventes_2024_2025": round(float(ventes.loc[2025] / ventes.loc[2024] - 1), 3)}
print("1. Puces :", json.dumps(res["puces"], ensure_ascii=False))

# =====================================================================================
# 2. Parc de puces et renouvellement (modèle stock-flux)
# =====================================================================================
# Ventes passées : 2022-2025 mesurées ; avant 2022, reconstituées en remontant au rythme des supercalculateurs.
passe = {a: float(ventes.loc[2022]) / (1 + r_puces) ** (2022 - a) for a in range(DEBUT_PARC, 2022)}
passe.update({int(a): float(x) for a, x in ventes.items()})


def part_retiree(age, duree):
    """Part d'une génération de puces retirée pendant sa année d'âge `age` (durée de vie ~ loi normale)."""
    cdf = lambda x: 0.5 * (1 + math.erf((x - duree) / (ECART_TYPE * math.sqrt(2))))
    return cdf(age) - cdf(age - 1)


def projeter(r_parc, duree, fin=2025 + 300):
    """Ventes futures quand le parc en service grandit de r_parc(t) l'année t.
    ventes(t) = (parc(t) - parc(t-1)) + puces retirées en t ;  parc(t) = parc(t-1) x (1 + r_parc(t))."""
    s = dict(passe)
    parc = sum(x * (1 - sum(part_retiree(k, duree) for k in range(1, 2025 - a + 1))) for a, x in s.items())
    parc_2025 = parc
    for t in range(2026, fin + 1):
        retirees = sum(x * part_retiree(t - a, duree) for a, x in s.items() if 0 < t - a <= 40)
        nouveau = parc * (1 + r_parc(t))
        s[t] = max(nouveau - parc + retirees, 0.0)
        parc = nouveau
    return s, parc_2025


# Les cinq scénarios de croissance du parc de puces
r_recent = float(ventes.loc[2025] / ventes.loc[2024] - 1)          # ventes 2024 -> 2025 (mesuré)
TAU, TAUS = 5, [3, 5, 8]                                           # courbe en S : vitesse du ralentissement (ans)


def courbe_s(tau):
    """Croissance qui part du rythme historique et diminue chaque année : r(t) = r0 x exp(-(t - 2025) / tau)."""
    return lambda t: r_puces * math.exp(-(t - 2025) / tau)


SCEN = {"1. parc stable (renouvellement seul)": lambda t: 0.0,
        "2. ralentissement fort (+15 %/an)": lambda t: .15,
        f"3. rythme récent (+{r_recent:.0%}/an, ventes 2024-2025)": lambda t: r_recent,
        f"4. rythme historique (+{r_puces:.0%}/an, supercalculateurs)": lambda t: r_puces,
        f"5. courbe en S (+{r_puces:.0%}/an qui ralentit, tau = {TAU} ans)": courbe_s(TAU)}
NOMS = list(SCEN)
proj = {(nom, L): projeter(f, L) for nom, f in SCEN.items() for L in DUREES}
proj_tau = {tau: projeter(courbe_s(tau), DUREE)[0] for tau in TAUS}
res["scenarios"] = {"noms": NOMS, "rythme_recent": round(r_recent, 3), "rythme_historique": round(r_puces, 3), "tau_retenu": TAU,
                    "taus_testes": TAUS, "croissance_courbe_s": {t: round(courbe_s(TAU)(t), 3) for t in (2026, 2030, 2035, 2040)}}
parc25 = {L: proj[(NOMS[0], L)][1] for L in DUREES}
plancher = {L: float(np.mean([proj[(NOMS[0], L)][0][t] for t in range(2026, 2061)])) for L in DUREES}   # moyenne 2026-2060
res["parc"] = {"duree_de_vie_retenue": DUREE, "durees_testees": DUREES, "ecart_type": ECART_TYPE,
               "parc_fin_2025": {L: round(x) for L, x in parc25.items()},
               "ventes_moyennes_2026_2060_si_parc_stable": {L: round(x) for L, x in plancher.items()}}
print("\n2. Parc :", json.dumps(res["parc"], ensure_ascii=False))

# =====================================================================================
# 3. Métaux : composition de l'A100, production et réserves
# =====================================================================================
comp = pd.read_csv(D / "composition" / "composition_a100_total.csv").set_index("element").grammes_par_carte
o = pd.read_parquet(D / "owid_minerals.parquet")
monde = o[o.country == "World"].set_index("year")
monde.index = monde.index.astype(int)
u = pd.read_csv(D / "usgs_mcs2026_commodities.csv", encoding="latin-1", low_memory=False)
u = u[u.Country.astype(str).str.contains("World", na=False)]
hist = pd.read_csv(D / "usgs_reserves_historique.csv")
UNITE = {"thousand metric tons": 1000, "metric tons": 1, "kilograms": .001}
METAUX = {  # élément : (nom, colonne Our World in Data, matière USGS, détail de production USGS, nom dans l'historique)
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
    val = str(x.Value.iat[0])
    return float(val.replace(",", "").replace(">", "")) * UNITE[x.Unit.iat[0]], val.startswith(">")


def premiere_annee(serie, seuil):
    return next((t for t in sorted(serie) if serie[t] >= seuil), None)


lignes = []
for el, (nom, col, mat, det, nom_hist) in METAUX.items():
    grammes = float(comp.get(el, 0))
    prod24, _ = usgs(mat, "Production", det, 2024)
    prod25, _ = usgs(mat, "Production", det, 2025)
    if el == "Pd":   # pas de réserves séparées : tous les platinoïdes (borne haute)
        reserves, au_moins = usgs("Platinum-Group Metals", "Reserves", "PGM reserves: rounded", 2025)
    else:
        reserves, au_moins = usgs(mat, "Reserves", "Reserves: rounded", 2025)
    g_ext, _ = taux(monde[col].dropna().loc[2000:2024])
    h_res = None
    if nom_hist:
        hc = hist[hist.minerai == nom_hist].sort_values("annee_donnees")
        h_res, _ = taux(pd.Series(hc.reserves.values, index=hc.annee_donnees.values))
    t24 = grammes * float(ventes.loc[2024]) / 1e6
    seuils = {}
    for nom_s in NOMS:     # première année où la part atteint 1 %, 10 %, 100 % de la production de 2024
        sp = proj[(nom_s, DUREE)][0]
        part = {t: grammes * sp[t] / 1e6 / prod24 for t in sp if t >= 2024}
        seuils[nom_s] = {f"{int(q * 100)} %": premiere_annee(part, q) for q in (.01, .10, 1.0)}
    lignes.append({
        "element": el, "metal": nom, "g_par_carte": round(grammes, 4),
        "tonnes_ventes_2024": round(t24, 2), "part_production_2024": t24 / prod24,
        "part_2024_intervalle_90": [grammes * ventes_tout.loc[2024, "Number of Units (5th percentile)"] / 1e6 / prod24,
                                    grammes * ventes_tout.loc[2024, "Number of Units (95th percentile)"] / 1e6 / prod24],
        "part_supercalculateurs_seuls_2024": grammes * float(clusters.loc[2024]) / 1e6 / prod24,
        "annees_seuils": seuils,
        "part_plancher_parc_stable": grammes * plancher[DUREE] / 1e6 / prod24,
        "production_2024_t": prod24, "production_2025_t": prod25, "reserves_t": reserves, "reserves_au_moins": au_moins,
        "annees_rythme_constant": round(reserves / prod25), "croissance_extraction": round(g_ext, 4),
        "croissance_reserves": None if h_res is None else round(h_res, 4)})
m = pd.DataFrame(lignes).sort_values("part_production_2024", ascending=False)
print("\n3. Parts de la production mondiale :")
print(m[["metal", "g_par_carte", "tonnes_ventes_2024", "part_production_2024", "part_supercalculateurs_seuls_2024",
         "part_plancher_parc_stable"]].to_string(index=False))
for nom_s in NOMS:
    print("  ", nom_s, {r_.metal: r_.annees_seuils[nom_s] for _, r_ in m.head(4).iterrows()})

# =====================================================================================
# 4. Modèle d'épuisement : extraction du reste du monde + GPU, contre les réserves
# =====================================================================================


def annees_epuisement(x, ventes_proj, h_res=0.0, horizon=300):
    """Première année n (n = 1 pour 2026) où l'extraction cumulée dépasse les réserves.
    extraction(n) = (production 2025 - GPU 2025) x (1 + croissance de l'extraction)^n  +  GPU(2025 + n)
    réserves(n)   = réserves 2025 x (1 + croissance des réserves)^n"""
    gpu = lambda t: x.g_par_carte * ventes_proj[t] / 1e6
    reste = x.production_2025_t - gpu(2025)
    cumul = 0.0
    for n in range(1, horizon + 1):
        cumul += reste * (1 + x.croissance_extraction) ** n + gpu(2025 + n)
        if cumul >= x.reserves_t * (1 + h_res) ** n:
            return n
    return None


modele = []
for _, x in m.iterrows():
    for nom_s in SCEN:
        for L in DUREES:
            s_proj = proj[(nom_s, L)][0]
            modele.append({"metal": x.metal, "scenario": nom_s, "duree_de_vie": L,
                           "reserves_figees": annees_epuisement(x, s_proj),
                           "avec_decouvertes": None if x.croissance_reserves is None else
                           annees_epuisement(x, s_proj, x.croissance_reserves)})
modele = pd.DataFrame(modele)
# référence : sans aucune puce
sans = {x.metal: (annees_epuisement(x, {t: 0.0 for t in range(2025, 2400)}),
                  None if x.croissance_reserves is None else annees_epuisement(x, {t: 0.0 for t in range(2025, 2400)}, x.croissance_reserves))
        for _, x in m.iterrows()}
cinq = modele[modele.duree_de_vie == DUREE]
tab_f = cinq.pivot(index="metal", columns="scenario", values="reserves_figees")[list(SCEN)]
tab_d = cinq.pivot(index="metal", columns="scenario", values="avec_decouvertes")[list(SCEN)]
tab_f.insert(0, "sans GPU", [sans[k][0] for k in tab_f.index])
tab_d.insert(0, "sans GPU", [sans[k][1] for k in tab_d.index])
print(f"\n4. Années avant épuisement (durée de vie {DUREE} ans) — réserves figées :\n", tab_f.to_string())
print("Avec découvertes :\n", tab_d.to_string())
for nom_s in NOMS[1:]:
    t_ = modele[modele.scenario == nom_s].pivot(index="metal", columns="duree_de_vie", values=["reserves_figees", "avec_decouvertes"])
    print(f"Sensibilité à la durée de vie — {nom_s} :\n", t_.to_string())
sens_tau = pd.DataFrame([{"metal": x.metal, "tau": tau, "reserves_figees": annees_epuisement(x, proj_tau[tau]),
                          "avec_decouvertes": None if x.croissance_reserves is None else annees_epuisement(x, proj_tau[tau], x.croissance_reserves)}
                         for _, x in m.iterrows() for tau in TAUS])
print("Sensibilité de la courbe en S à tau (durée de vie 5 ans) :\n",
      sens_tau.pivot(index="metal", columns="tau", values=["reserves_figees", "avec_decouvertes"]).to_string())
res["sensibilite_tau"] = sens_tau.to_dict(orient="records")

res["metaux"] = m.to_dict(orient="records")
res["modele"] = modele.to_dict(orient="records")
res["sans_gpu"] = {k: {"reserves_figees": a, "avec_decouvertes": b} for k, (a, b) in sans.items()}

# =====================================================================================
# Figures
# =====================================================================================
COUL = ["#9aa4ad", "#8fb6f0", "#4f8ee6", "#1c4fa3", "#c27a2a"]

# A. combien de puces : supercalculateurs et ventes
fig, ax = plt.subplots(figsize=(8.5, 4))
x = clusters.loc[2010:2024]
ax.bar(x.index - .2, x.values, width=.4, color="#9aa4ad", label="puces des supercalculateurs recensés")
ax.bar(ventes.index + .2, ventes.values, width=.4, color="#2a6fdb", label="puces d'IA vendues (toutes marques)")
tt = np.arange(2014, 2025)
b, a0 = np.polyfit(clusters.loc[2014:2024].index, np.log(clusters.loc[2014:2024].values), 1)
ax.plot(tt, np.exp(a0 + b * tt), color="black", ls="--", label=f"tendance des supercalculateurs : +{r_puces:.0%}/an")
ax.set(yscale="log", ylabel="puces par an (échelle log)", title="Combien de puces d'IA chaque année (Epoch AI)")
ax.legend(fontsize=8)
fig.tight_layout(); fig.savefig(F / "gpu_1_rythme_puces.png"); plt.close(fig)

# B. ventes futures selon le rythme du parc et la durée de vie
fig, ax = plt.subplots(figsize=(8.5, 4.2))
ans = np.arange(2022, 2046)
for (nom_s, coul) in zip(SCEN, COUL):
    s5 = [proj[(nom_s, DUREE)][0][t] for t in ans]
    lo = [min(proj[(nom_s, L)][0][t] for L in DUREES) for t in ans]
    hi = [max(proj[(nom_s, L)][0][t] for L in DUREES) for t in ans]
    ax.plot(ans, s5, color=coul, lw=2, label=nom_s)
    ax.fill_between(ans, lo, hi, color=coul, alpha=.15)
ax.scatter(ventes.index, ventes.values, color="black", zorder=3, s=18, label="ventes mesurées")
ax.set(yscale="log", ylabel="puces produites par an (échelle log)", xlabel="année",
       title=f"Puces à produire : croissance du parc + renouvellement\n(trait : durée de vie {DUREE} ans ; bande : 3 à 9 ans)")
ax.legend(fontsize=7.5)
fig.tight_layout(); fig.savefig(F / "gpu_2_ventes_projetees.png"); plt.close(fig)

# C. part de la production mondiale (2024) et projection
fig, axs = plt.subplots(1, 2, figsize=(13, 4.4), gridspec_kw={"width_ratios": [1, 1.4]})
ax = axs[0]
x = m.sort_values("part_production_2024")
ax.barh(x.metal, x.part_production_2024 * 100, color="#c27a2a")
for i, val in enumerate(x.part_production_2024 * 100):
    ax.text(val, i, " < 0,0001 %" if val < 1e-4 else f" {val:.4f} %".replace(".", ","), va="center", fontsize=8)
ax.set(xscale="log", xlim=(1e-6, 10), xlabel="% de la production mondiale 2024 (échelle log)",
       title="Métaux des puces d'IA vendues en 2024")
ax = axs[1]
ans = np.arange(2024, 2046)
pdl, cu = m.set_index("metal").loc["Palladium"], m.set_index("metal").loc["Cuivre"]
for nom_s, coul in zip(NOMS, COUL):
    sp = proj[(nom_s, DUREE)][0]
    ax.plot(ans, [pdl.g_par_carte * sp[t] / 1e6 / pdl.production_2024_t * 100 for t in ans], color=coul, lw=2, label=nom_s)
    ax.plot(ans, [cu.g_par_carte * sp[t] / 1e6 / cu.production_2024_t * 100 for t in ans], color=coul, lw=1, ls=":")
ax.axhline(100, color="black", lw=.8, ls="--"); ax.text(2024.5, 130, "toute la production mondiale de 2024", fontsize=8)
ax.set(yscale="log", ylim=(1e-3, 1e3), xlabel="année", ylabel="% de la production mondiale de 2024",
       title="Palladium (trait plein) et cuivre (pointillé) selon les 5 scénarios")
ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda val, _: f"{val:g} %"))
ax.legend(fontsize=7, loc="lower right")
fig.tight_layout(); fig.savefig(F / "gpu_3_part_production.png"); plt.close(fig)

# D. années avant épuisement
noms_col = ["sans GPU"] + NOMS
sans_decouv = set(m.loc[m.croissance_reserves.isna(), "metal"])
ordre = tab_f[NOMS[3]].astype(float).sort_values(ascending=False).index
yy = np.arange(len(ordre))
fig, axs = plt.subplots(1, 2, figsize=(14, 6.5), sharey=True)
for ax, tab, titre in [(axs[0], tab_f, "Réserves connues aujourd'hui"), (axs[1], tab_d, "Avec découvertes (tendance 2000-2025)")]:
    for k, (nom_s, coul) in enumerate(zip(noms_col, ["#d9dde1"] + COUL)):
        val = tab.loc[ordre, nom_s].astype(float).fillna(300)
        if tab is tab_d:
            val[np.array([mt in sans_decouv for mt in ordre])] = 0
        ax.barh(yy + (2.5 - k) * .13, val.clip(upper=300), height=.13, color=coul, label=nom_s)
    if tab is tab_d:
        for yi, mt in zip(yy, ordre):
            if mt in sans_decouv:
                ax.text(5, yi, "pas de donnée sur les découvertes", va="center", fontsize=8, color="#555")
    ax.set_yticks(yy); ax.set_yticklabels(ordre)
    ax.set(xlim=(0, 310), xlabel="années avant épuisement (barre à 300 = plus de 300 ans)", title=titre)
axs[0].legend(fontsize=7.5, title=f"parc de puces (durée de vie {DUREE} ans)", title_fontsize=8, loc="upper right")
fig.tight_layout(); fig.savefig(F / "gpu_4_epuisement.png"); plt.close(fig)

# E. l'essentiel : les quatre métaux sensibles aux GPU, une barre par scénario
SENSIBLES = [("Palladium", tab_f, "réserves connues"), ("Cuivre", tab_d, "avec découvertes"),
             ("Argent", tab_d, "avec découvertes"), ("Nickel", tab_d, "avec découvertes")]
cols = ["sans GPU", NOMS[0], NOMS[4], NOMS[1], NOMS[2], NOMS[3]]
etiq = ["sans GPU", "1. parc stable", "5. courbe en S", "2. +15 %/an", f"3. +{r_recent:.0%}/an (récent)", f"4. +{r_puces:.0%}/an (historique)"]
coul5 = ["#d9dde1", "#9aa4ad", "#c27a2a", "#8fb6f0", "#4f8ee6", "#1c4fa3"]
fig, axs = plt.subplots(1, 4, figsize=(15, 4.6), sharey=True)
for ax, (mt, tab, quoi) in zip(axs, SENSIBLES):
    vals = [tab.loc[mt, c] for c in cols]
    hauteur = [150 if pd.isna(v_) else min(float(v_), 150) for v_ in vals]
    ax.barh(range(len(cols))[::-1], hauteur, color=coul5)
    for yi, v_ in zip(range(len(cols))[::-1], vals):
        txt = " plus de 300 ans" if pd.isna(v_) else f" {int(v_)} ans (vers {2025 + int(v_)})"
        ax.text(min(150, 150 if pd.isna(v_) else float(v_)), yi, txt, va="center", fontsize=8)
    ax.set(xlim=(0, 230), title=f"{mt} ({quoi})", xlabel="années avant épuisement")
    ax.set_yticks(range(len(cols))[::-1]); ax.set_yticklabels(etiq)
fig.suptitle("Dans combien d'années les réserves seraient épuisées, selon la croissance des puces d'IA", y=1.0)
fig.tight_layout(); fig.savefig(F / "gpu_5_epuisement_essentiel.png", bbox_inches="tight"); plt.close(fig)

(R / "gpu_minerais.json").write_text(json.dumps(res, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
print("\nFigures dans figures/gpu_*.png, chiffres dans resultats/gpu_minerais.json")
