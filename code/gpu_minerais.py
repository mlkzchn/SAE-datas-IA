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

# Dessine les figures dans des fichiers, sans ouvrir de fenêtre (à faire avant d'importer pyplot).
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# Chemins calculés depuis l'emplacement du script : il marche quel que soit le dossier d'où on le lance.
RACINE = Path(__file__).resolve().parent.parent
D, F, R = RACINE / "donnees", RACINE / "figures", RACINE / "resultats"
F.mkdir(exist_ok=True)
R.mkdir(exist_ok=True)
plt.rcParams.update({"figure.dpi": 130, "font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.alpha": .25})
# Tous les chiffres clés, écrits à la fin dans resultats/gpu_minerais.json.
res = {}

DUREES = [3, 5, 9]          # durée de vie moyenne des puces (ans) : 5 retenu par Epoch AI, 3 et 9 testés
DUREE = 5
ECART_TYPE = 1.5            # écart-type de la durée de vie (Epoch AI)
DEBUT_PARC = 2005           # première année reconstituée du parc


def taux(serie):
    """Croissance annuelle par régression du logarithme sur le temps, et R²."""
    # Si une série croît de r par an, log(série) est une droite de pente log(1 + r) :
    # on ajuste cette droite, puis r = exp(pente) - 1. Le logarithme exige des valeurs > 0.
    s = serie[serie > 0]
    x = np.asarray(s.index, float)
    return float(np.exp(np.polyfit(x, np.log(s.values), 1)[0]) - 1), float(np.corrcoef(x, np.log(s.values))[0, 1] ** 2)


def sauver(fig, nom, **options):
    """Enregistre une figure dans figures/ puis la ferme."""
    fig.tight_layout()
    fig.savefig(F / nom, **options)
    plt.close(fig)


# =====================================================================================
# 1. Combien de puces : ventes (point de départ) et supercalculateurs (rythme sur 10 ans)
# =====================================================================================
# Estimation centrale d'Epoch AI et bornes de son intervalle à 90 %.
UNITES = ["Number of Units", "Number of Units (5th percentile)", "Number of Units (95th percentile)"]
v = pd.read_csv(D / "epoch_ventes_puces" / "ai_chip_sales_timelines_by_chip.csv")
# Année de début de chaque période de ventes, puis colonnes en nombres (texte illisible -> NaN).
v["an"] = pd.to_datetime(v["Start date"]).dt.year
for col in UNITES:
    v[col] = pd.to_numeric(v[col], errors="coerce")
ventes_tout = v.groupby("an")[UNITES].sum()
ventes = ventes_tout.loc[2022:2025, "Number of Units"]                 # 2026 incomplet (données jusqu'à septembre)
# Contrôles : ventes de Nvidia seul, et ventes par fabricant.
nvidia = v[v["Chip manufacturer"] == "Nvidia"].groupby("an")["Number of Units"].sum().loc[2022:2025]
par_marque = v[v.an <= 2025].groupby(["an", "Chip manufacturer"])["Number of Units"].sum().unstack().fillna(0)

# Supercalculateurs recensés : nombre de puces mises en service chaque année.
g = pd.read_csv(D / "epoch_gpu_clusters.csv", low_memory=False)
g["annee"] = pd.to_datetime(g["First Operational Date"], errors="coerce").dt.year
# Les quantités sont écrites « 10,000 » : on retire la virgule avant la conversion.
g["puces"] = pd.to_numeric(g["Chip quantity (primary)"].astype(str).str.replace(",", ""), errors="coerce")
clusters = g.dropna(subset=["annee", "puces"]).groupby("annee").puces.sum()
clusters.index = clusters.index.astype(int)

# Rythme sur 10 ans (2014-2024), puis le même calcul sur d'autres fenêtres,
# pour vérifier que le résultat dépend peu des années choisies.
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
# ventes(a) = ventes(2022) / (1 + r)^(2022 - a), pour a de 2005 à 2021.
passe = {a: float(ventes.loc[2022]) / (1 + r_puces) ** (2022 - a) for a in range(DEBUT_PARC, 2022)}
passe.update({int(a): float(x) for a, x in ventes.items()})


def part_retiree(age, duree):
    """Part d'une génération de puces retirée pendant sa année d'âge `age` (durée de vie ~ loi normale)."""
    # cdf(x) = part des puces déjà retirées à l'âge x (fonction de répartition de la loi normale).
    def cdf(x):
        return 0.5 * (1 + math.erf((x - duree) / (ECART_TYPE * math.sqrt(2))))
    return cdf(age) - cdf(age - 1)


def projeter(r_parc, duree, fin=2025 + 300):
    """Ventes futures quand le parc en service grandit de r_parc(t) l'année t.
    ventes(t) = (parc(t) - parc(t-1)) + puces retirées en t ;  parc(t) = parc(t-1) x (1 + r_parc(t))."""
    s = dict(passe)
    # Parc fin 2025 : chaque génération vendue, moins la part déjà retirée.
    parc = sum(x * (1 - sum(part_retiree(k, duree) for k in range(1, 2025 - a + 1))) for a, x in s.items())
    parc_2025 = parc
    for t in range(2026, fin + 1):
        # Puces de chaque génération qui arrivent en fin de vie l'année t (au-delà de 40 ans : plus rien).
        retirees = sum(x * part_retiree(t - a, duree) for a, x in s.items() if 0 < t - a <= 40)
        nouveau = parc * (1 + r_parc(t))
        # À produire = croissance du parc + remplacement des puces retirées (jamais négatif).
        s[t] = max(nouveau - parc + retirees, 0.0)
        parc = nouveau
    return s, parc_2025


# Les cinq scénarios de croissance du parc de puces
r_recent = float(ventes.loc[2025] / ventes.loc[2024] - 1)          # ventes 2024 -> 2025 (mesuré)
TAU, TAUS = 5, [3, 5, 8]                                           # courbe en S : vitesse du ralentissement (ans)


def courbe_s(tau):
    """Croissance qui part du rythme historique et diminue chaque année : r(t) = r0 x exp(-(t - 2025) / tau)."""
    return lambda t: r_puces * math.exp(-(t - 2025) / tau)


# Chaque scénario est une fonction : année t -> croissance du parc cette année-là.
SCEN = {"1. parc stable (renouvellement seul)": lambda t: 0.0,
        "2. ralentissement fort (+15 %/an)": lambda t: .15,
        f"3. rythme récent (+{r_recent:.0%}/an, ventes 2024-2025)": lambda t: r_recent,
        f"4. rythme historique (+{r_puces:.0%}/an, supercalculateurs)": lambda t: r_puces,
        f"5. courbe en S (+{r_puces:.0%}/an qui ralentit, tau = {TAU} ans)": courbe_s(TAU)}
NOMS = list(SCEN)
# proj[(scénario, durée de vie)] = (puces produites par année, parc fin 2025).
proj = {(nom, L): projeter(f, L) for nom, f in SCEN.items() for L in DUREES}
proj_tau = {tau: projeter(courbe_s(tau), DUREE)[0] for tau in TAUS}
res["scenarios"] = {"noms": NOMS, "rythme_recent": round(r_recent, 3), "rythme_historique": round(r_puces, 3), "tau_retenu": TAU,
                    "taus_testes": TAUS, "croissance_courbe_s": {t: round(courbe_s(TAU)(t), 3) for t in (2026, 2030, 2035, 2040)}}
# Avec un parc stable, on ne fabrique que pour remplacer : c'est le minimum de puces à produire.
parc25 = {L: proj[(NOMS[0], L)][1] for L in DUREES}
plancher = {L: float(np.mean([proj[(NOMS[0], L)][0][t] for t in range(2026, 2061)])) for L in DUREES}   # moyenne 2026-2060
res["parc"] = {"duree_de_vie_retenue": DUREE, "durees_testees": DUREES, "ecart_type": ECART_TYPE,
               "parc_fin_2025": {L: round(x) for L, x in parc25.items()},
               "ventes_moyennes_2026_2060_si_parc_stable": {L: round(x) for L, x in plancher.items()}}
print("\n2. Parc :", json.dumps(res["parc"], ensure_ascii=False))

# =====================================================================================
# 3. Métaux : composition de l'A100, production et réserves
# =====================================================================================
# Grammes de chaque élément dans une carte A100 (Falk et al. 2025).
comp = pd.read_csv(D / "composition" / "composition_a100_total.csv").set_index("element").grammes_par_carte
# Extraction mondiale annuelle de chaque minerai depuis 1900 (Our World in Data).
o = pd.read_parquet(D / "owid_minerals.parquet")
monde = o[o.country == "World"].set_index("year")
monde.index = monde.index.astype(int)
# USGS 2026 : production et réserves de 2024-2025 ; on ne garde que les lignes « World ».
u = pd.read_csv(D / "usgs_mcs2026_commodities.csv", encoding="latin-1", low_memory=False)
u = u[u.Country.astype(str).str.contains("World", na=False)]
# Réserves et production relevées dans les éditions USGS 2000, 2005, ..., 2025.
hist = pd.read_csv(D / "usgs_reserves_historique.csv")
# Conversion des unités USGS en tonnes.
UNITE = {"thousand metric tons": 1000, "metric tons": 1, "kilograms": .001}
METAUX = {  # élément : (nom, colonne Our World in Data, matière USGS, détail de production USGS, nom dans l'historique)
    "Cu": ("Cuivre", "production_copper_mine_tonnes", "Copper", "Mine production: rounded", "Cuivre"),
    "Sn": ("Étain", "production_tin_mine_tonnes", "Tin", "Mine production: rounded", "Étain"),
    "Ni": ("Nickel", "production_nickel_mine_tonnes", "Nickel", "Mine production: rounded", "Nickel"),
    "Zn": ("Zinc", "production_zinc_mine_tonnes", "Zinc", "Mine production: rounded", "Zinc"),
    "Pb": ("Plomb", "production_lead_mine_tonnes", "Lead", "Mine production: rounded", "Plomb"),
    "Ag": ("Argent", "production_silver_mine_tonnes", "Silver", "Mine production: rounded", "Argent"),
    "Pd": ("Palladium", "production_platinum_group_metals_mine__palladium_tonnes", "Palladium",
           "Mine production: Palladium, rounded", "Platinoïdes"),
    "Sb": ("Antimoine", "production_antimony_mine_tonnes", "Antimony", "Mine production: rounded", None),
    "Au": ("Or", "production_gold_mine_tonnes", "Gold", "Mine production: rounded", "Or"),
    "Co": ("Cobalt", "production_cobalt_mine_tonnes", "Cobalt", "Mine production: rounded", "Cobalt"),
}


def usgs(matiere, stat, detail, annee):
    """Valeur mondiale USGS 2026 en tonnes, et si elle est donnée comme un minimum (« > »)."""
    x = u[(u.Commodity == matiere) & (u.Statistics == stat) & (u.Statistics_detail == detail)
          & (u.Year.astype(str) == str(annee))]
    val = str(x.Value.iat[0])
    return float(val.replace(",", "").replace(">", "")) * UNITE[x.Unit.iat[0]], val.startswith(">")


def historique(nom_hist):
    """Lignes d'un minerai dans l'historique des éditions USGS, de la plus ancienne à la plus récente."""
    return hist[hist.minerai == nom_hist].sort_values("annee_donnees")


def en_tonnes(hc):
    """Facteur pour passer les colonnes de l'historique en tonnes."""
    return np.where(hc.unite == "milliers de t", 1000, 1)


# Première année où la série atteint le seuil, ou None si jamais.
def premiere_annee(serie, seuil):
    return next((t for t in sorted(serie) if serie[t] >= seuil), None)


def ajouts_historiques(nom_hist, col, reserves_2025, ext_2025, au_moins_2025):
    """Les réserves USGS sont des réserves RESTANTES : chaque édition a déjà retiré ce qui a été extrait.
    Ajouts bruts entre deux éditions = réserves(fin) - réserves(début) + extraction cumulée entre les deux
    (découvertes et réévaluations dues aux prix et aux techniques). Dernier point : 2025, d'après USGS 2026."""
    hc = historique(nom_hist)
    k = en_tonnes(hc)
    an = list(hc.annee_donnees) + [2025]
    rv = list(hc.reserves * k) + [reserves_2025]
    pr = list(hc.production * k) + [ext_2025]
    am = list(hc.au_moins.astype(bool)) + [au_moins_2025]
    out = []
    for i in range(1, len(an)):
        a, b = an[i - 1], an[i]
        if col:      # extraction annuelle d'Our World in Data (USGS et BGS, chiffres révisés) ; 2025 : USGS 2026
            ext = float(monde[col].loc[a + 1:min(b, 2024)].sum()) + (ext_2025 if b == 2025 else 0)
        else:        # platinoïdes : platine + palladium, seulement dans les éditions USGS ; interpolation linéaire
            ext = (b - a) * (pr[i - 1] + pr[i]) / 2
        aj = rv[i] - rv[i - 1] + ext
        out.append({"minerai": nom_hist, "periode": f"{a}-{b}", "reserves_debut_t": rv[i - 1], "reserves_fin_t": rv[i],
                    "variation_t": rv[i] - rv[i - 1], "extraction_t": round(ext), "ajouts_t": round(aj),
                    "ajouts_par_an_t": round(aj / (b - a)), "ajouts_sur_extraction": round(aj / ext, 2),
                    "fin_au_moins": bool(am[i])})
    return out


# Pour chaque métal : tonnes dans les puces, part de la production mondiale, réserves,
# croissance de l'extraction et ajouts historiques aux réserves.
lignes, table_ajouts = [], []
for el, (nom, col, mat, det, nom_hist) in METAUX.items():
    grammes = float(comp.get(el, 0))
    prod24, _ = usgs(mat, "Production", det, 2024)
    prod25, _ = usgs(mat, "Production", det, 2025)
    if el == "Pd":   # pas de réserves de palladium seul : bilan sur tous les platinoïdes (réserves, ajouts, extraction)
        reserves, au_moins = usgs("Platinum-Group Metals", "Reserves", "PGM reserves: rounded", 2025)
        ext25 = prod25 + usgs("Platinum", "Production", "Mine production: Platinum, rounded", 2025)[0]
        hc = historique(nom_hist)   # Our World in Data : palladium depuis 2020 seulement
        g_ext, _ = taux(pd.Series(hc.production.values, index=hc.annee_donnees.values))
    else:
        reserves, au_moins = usgs(mat, "Reserves", "Reserves: rounded", 2025)
        ext25 = prod25
        g_ext, _ = taux(monde[col].dropna().loc[2000:2024])
    h_res, aj_moy, aj_rec = None, None, None
    if nom_hist:
        hc = historique(nom_hist)
        h_res, _ = taux(pd.Series(hc.reserves.values, index=hc.annee_donnees.values))
        ta = ajouts_historiques(nom_hist, None if el == "Pd" else col, reserves, ext25, au_moins)
        table_ajouts += ta
        aj_moy = sum(t_["ajouts_t"] for t_ in ta) / (2025 - 1999)                                 # moyenne 1999-2025
        aj_rec = sum(t_["ajouts_t"] for t_ in ta if int(t_["periode"][:4]) >= 2019) / (2025 - 2019)  # 2019-2025
    # Tonnes de métal dans les puces vendues en 2024 (grammes -> tonnes : / 1 000 000).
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
        "extraction_bilan_2025_t": ext25, "annees_rythme_constant": round(reserves / ext25),
        "croissance_extraction": round(g_ext, 4), "croissance_reserves": None if h_res is None else round(h_res, 4),
        "ajouts_moyens_t_an": aj_moy, "ajouts_recents_t_an": aj_rec})
# Une ligne par métal, du plus touché au moins touché par les puces.
m = pd.DataFrame(lignes).sort_values("part_production_2024", ascending=False)
par_metal = m.set_index("metal")     # les mêmes lignes, indexées par le nom du métal
print("\n3. Parts de la production mondiale :")
print(m[["metal", "g_par_carte", "tonnes_ventes_2024", "part_production_2024", "part_supercalculateurs_seuls_2024",
         "part_plancher_parc_stable"]].to_string(index=False))
for nom_s in NOMS:
    print("  ", nom_s, {r_.metal: r_.annees_seuils[nom_s] for _, r_ in m.head(4).iterrows()})

table_ajouts = pd.DataFrame(table_ajouts)
table_ajouts.to_csv(R / "reserves_ajouts.csv", index=False)
print("\n3 bis. Ajouts bruts aux réserves (réserves fin - réserves début + extraction) :")
print(table_ajouts[["minerai", "periode", "variation_t", "extraction_t", "ajouts_par_an_t",
                    "ajouts_sur_extraction"]].to_string(index=False))
print(m[["metal", "extraction_bilan_2025_t", "ajouts_moyens_t_an", "ajouts_recents_t_an",
         "croissance_extraction"]].to_string(index=False))

# =====================================================================================
# 4. Bilan annuel des réserves : R(t) = R(t-1) + ajouts - extraction (reste du monde + GPU)
# =====================================================================================
# Référence : aucune puce d'IA produite.
SANS_PUCE = {t: 0.0 for t in range(2025, 2400)}


def tonnes_puces(x, ventes_proj, t):
    """Tonnes du métal x contenues dans les puces produites l'année t."""
    return x.g_par_carte * ventes_proj[t] / 1e6


def bilan(x, ventes_proj, ajouts=0.0, horizon=300):
    """Bilan annuel des réserves restantes, en tonnes, à partir de celles de fin 2025 (USGS 2026) :
        R(2025 + n) = R(2025 + n - 1) + ajouts - extraction(n)
        extraction(n) = (extraction 2025 - GPU 2025) x (1 + croissance de l'extraction)^n + GPU(2025 + n)
    Rend la première année n (n = 1 pour 2026) où R <= 0, ou None si pas avant l'horizon, et la trajectoire de R."""
    # Extraction hors puces d'IA en 2025 ; elle grandit ensuite au rythme historique de l'extraction.
    reste = x.extraction_bilan_2025_t - tonnes_puces(x, ventes_proj, 2025)
    traj = [x.reserves_t]
    for n in range(1, horizon + 1):
        # Réserves de l'année = réserves précédentes + ajouts - extraction hors puces - métal des puces.
        traj.append(traj[-1] + ajouts - reste * (1 + x.croissance_extraction) ** n - tonnes_puces(x, ventes_proj, 2025 + n))
        if traj[-1] <= 0:
            return n, traj
    return None, traj


def bilan_plafonne(x, ventes_proj, k, plafond, deja_extrait, horizon=300):
    """MODÈLE PRINCIPAL (cuivre, palladium). Découvertes proportionnelles à l'extraction du reste du monde
    (k x extraction, k mesuré sur 1999-2025), sans dépasser les ressources mondiales estimées par l'USGS :
    réserves + tout ce qui a été extrait depuis l'année du plafond <= plafond.
        R(2025 + n) = R(2025 + n - 1) + min(k x extraction hors IA(n), place sous le plafond) - extraction hors IA(n) - GPU(2025 + n)
    Rend la première année n où R <= 0 (ou None) et la trajectoire de R."""
    gpu = lambda t: x.g_par_carte * ventes_proj[t] / 1e6
    reste = x.extraction_bilan_2025_t - gpu(2025)
    R, cum, traj = x.reserves_t, deja_extrait, [x.reserves_t]
    for n in range(1, horizon + 1):
        e = reste * (1 + x.croissance_extraction) ** n
        # e : extraction hors puces ; les ajouts ne font jamais dépasser le plafond, ni ne retirent de réserves.
        aj = max(0.0, min(k * e, plafond - (R + cum)))
        R += aj - e - gpu(2025 + n)
        cum += e + gpu(2025 + n)
        traj.append(R)
        if R <= 0:
            return n, traj
    return None, traj


def annees(x, ventes_proj, ajouts):
    """Années avant épuisement ; ajouts : 'aucun', 'moyens' (1999-2025) ou 'recents' (2019-2025)."""
    if ajouts == "aucun":
        return bilan(x, ventes_proj)[0]
    a = x.ajouts_moyens_t_an if ajouts == "moyens" else x.ajouts_recents_t_an
    return None if pd.isna(a) else bilan(x, ventes_proj, a)[0]


# Toutes les combinaisons : métal x scénario x durée de vie x hypothèse sur les ajouts.
modele = pd.DataFrame([{"metal": x.metal, "scenario": nom_s, "duree_de_vie": L,
                        "sans_ajouts": annees(x, proj[(nom_s, L)][0], "aucun"),
                        "avec_ajouts": annees(x, proj[(nom_s, L)][0], "moyens"),
                        "avec_ajouts_recents": annees(x, proj[(nom_s, L)][0], "recents")}
                       for _, x in m.iterrows() for nom_s in SCEN for L in DUREES])
# La même chose sans puces d'IA, pour comparer.
sans = {x.metal: {q: annees(x, SANS_PUCE, a) for q, a in
                  [("sans_ajouts", "aucun"), ("avec_ajouts", "moyens"), ("avec_ajouts_recents", "recents")]}
        for _, x in m.iterrows()}
# Tableaux affichés : une ligne par métal, une colonne par scénario (durée de vie retenue).
cinq = modele[modele.duree_de_vie == DUREE]
tabs = {}
for q in ["sans_ajouts", "avec_ajouts", "avec_ajouts_recents"]:
    tabs[q] = cinq.pivot(index="metal", columns="scenario", values=q)[list(SCEN)]
    tabs[q].insert(0, "sans GPU", [sans[k][q] for k in tabs[q].index])
    print(f"\n4. Années avant épuisement (durée de vie {DUREE} ans) — {q} :\n", tabs[q].to_string())
tab_f, tab_d = tabs["sans_ajouts"], tabs["avec_ajouts"]
# Sensibilité à la durée de vie (3, 5, 9 ans)...
for nom_s in NOMS[1:]:
    t_ = modele[modele.scenario == nom_s].pivot(index="metal", columns="duree_de_vie", values=["sans_ajouts", "avec_ajouts"])
    print(f"Sensibilité à la durée de vie — {nom_s} :\n", t_.to_string())
# ... et à la vitesse de ralentissement de la courbe en S.
sens_tau = pd.DataFrame([{"metal": x.metal, "tau": tau, "sans_ajouts": annees(x, proj_tau[tau], "aucun"),
                          "avec_ajouts": annees(x, proj_tau[tau], "moyens")}
                         for _, x in m.iterrows() for tau in TAUS])
print("Sensibilité de la courbe en S à tau (durée de vie 5 ans) :\n",
      sens_tau.pivot(index="metal", columns="tau", values=["sans_ajouts", "avec_ajouts"]).to_string())
res["sensibilite_tau"] = sens_tau.to_dict(orient="records")

res["metaux"] = m.to_dict(orient="records")
res["ajouts_historiques"] = table_ajouts.to_dict(orient="records")
res["modele"] = modele.to_dict(orient="records")

# =====================================================================================
# 4 ter. MODÈLE PRINCIPAL pour le cuivre et le palladium : découvertes proportionnelles à l'extraction,
# plafonnées par les ressources USGS. C'est celui qui prédit le mieux les réserves passées (validation, partie 4 bis).
# L'ancien modèle (ajouts constants, partie 4) devient un test de robustesse ; les autres métaux le gardent
# (pas de plafond de ressources utilisable pour l'argent et l'étain).
# =====================================================================================
METAUX_S4 = ["Cuivre", "Palladium"]
# Nom de chaque métal dans l'historique USGS (le palladium y est compté avec les platinoïdes).
NOM_HIST = {v[0]: v[4] for v in METAUX.values()}
PLAFONDS = {"Cuivre": (5.0e9, 2015, "production_copper_mine_tonnes"),   # MCS 2025 p. 69 : 1,5 + 3,5 Gt, état 2015
            "Palladium": (100_000.0, 2024, None)}                        # MCS 2025 p. 141 : plus de 100 millions de kg
PARAM = {}
for mt in METAUX_S4:
    plafond, annee, col = PLAFONDS[mt]
    x = par_metal.loc[mt]
    t_ = table_ajouts[table_ajouts.minerai == NOM_HIST[mt]]
    # k = tonnes ajoutées aux réserves pour une tonne extraite ; deja = extrait depuis l'année du plafond.
    k = t_.ajouts_t.sum() / t_.extraction_t.sum()            # découvert / extrait, 1999-2025
    deja = x.extraction_bilan_2025_t + (float(monde[col].loc[annee + 1:2024].sum()) if col else 0.0)
    PARAM[mt] = (k, plafond, deja)


def principal(mt, ventes_proj, croissance=None):
    x = m.set_index("metal").loc[mt].copy()
    if croissance is not None:
        x["croissance_extraction"] = croissance
    return bilan_plafonne(x, ventes_proj, *PARAM[mt])


princ, princ_L = [], []
for mt in METAUX_S4:
    ligne = {"metal": mt, "k": round(PARAM[mt][0], 3), "plafond_t": PARAM[mt][1], "sans GPU": principal(mt, SANS_PUCE)[0]}
    for nom_s in SCEN:
        ligne[nom_s] = principal(mt, proj[(nom_s, DUREE)][0])[0]
        princ_L += [{"metal": mt, "scenario": nom_s, "duree_de_vie": L, "annees": principal(mt, proj[(nom_s, L)][0])[0]}
                    for L in DUREES]
    princ_L += [{"metal": mt, "scenario": f"courbe en S, tau = {tau}", "duree_de_vie": DUREE,
                 "annees": principal(mt, proj_tau[tau])[0]} for tau in TAUS]
    princ.append(ligne)
princ = pd.DataFrame(princ)
princ_L = pd.DataFrame(princ_L)
print("\n4 ter. MODÈLE PRINCIPAL (cuivre, palladium) : découvertes proportionnelles, plafonnées :\n", princ.to_string(index=False))
print("Sensibilité à la durée de vie et à tau :\n", princ_L.to_string(index=False))

# Tests de robustesse : (a) ancien modèle, ajouts constants ; (b) extraction hors IA constante (hypothèse de l'enseignant)
test_constants = tab_d.loc[METAUX_S4, ["sans GPU"] + NOMS].reset_index()
test2 = []
for mt in METAUX_S4:
    ligne = {"metal": mt, "sans GPU": principal(mt, SANS_PUCE, 0.0)[0]}
    for nom_s in SCEN:
        ligne[nom_s] = principal(mt, proj[(nom_s, DUREE)][0], 0.0)[0]
    test2.append(ligne)
test2 = pd.DataFrame(test2)
print("\n4 quater. Test (a), ajouts constants (ancien modèle) :\n", test_constants.to_string(index=False))
print("Test (b), extraction hors IA constante :\n", test2.to_string(index=False))
res["modele_principal_cu_pd"] = princ.to_dict(orient="records")
res["modele_principal_sensibilite"] = princ_L.to_dict(orient="records")
res["test_ajouts_constants"] = test_constants.to_dict(orient="records")
res["test_extraction_hors_ia_constante"] = test2.to_dict(orient="records")
res["sans_gpu"] = sans

# =====================================================================================
# 4 bis. Validation sur le passé : la même méthode, appliquée comme si on était en 2004 ou en 2009
# =====================================================================================


def serie_extraction(el):
    """Extraction mondiale annuelle (t) : Our World in Data ; platinoïdes : éditions USGS interpolées (1999-2024)."""
    _, col, _, _, nom_hist = METAUX[el]
    if el != "Pd":
        return monde[col].dropna().astype(float)
    hc = historique(nom_hist)
    serie = pd.Series(hc.production.values.astype(float), index=hc.annee_donnees.values)
    return serie.reindex(range(1999, 2025)).interpolate()


def prolonger(s, debut, fin, jusqua):
    """Comme le modèle : croissance par régression log-linéaire sur [debut, fin], appliquée au niveau de l'année fin."""
    g, _ = taux(s.loc[debut:fin])
    return {t: s.loc[fin] * (1 + g) ** (t - fin) for t in range(fin + 1, jusqua + 1)}


# Test 1 : en 2004, tendance 1980-2004 ; extraction cumulée 2005-2024 prédite contre réelle (naïf : niveau 2004 constant)
val_ext = []
for el, (nom, *_) in METAUX.items():
    if el == "Pd":    # pas d'extraction de platinoïdes avant 1999 dans nos données
        continue
    s = serie_extraction(el)
    pred, vrai = sum(prolonger(s, 1980, 2004, 2024).values()), float(s.loc[2005:2024].sum())
    val_ext.append({"metal": nom, "predit_t": round(pred), "reel_t": round(vrai), "erreur_modele": pred / vrai - 1,
                    "erreur_naive_constante": 20 * s.loc[2004] / vrai - 1})
val_ext = pd.DataFrame(val_ext)

# Test 2 : en 2009, bilan annuel contre les réserves publiées en 2014, 2019, 2024. Ajouts proportionnels à
# l'extraction (modèle principal, k mesuré sur 1999-2009) ou constants (ancien modèle, moyenne 1999-2009) ;
# extraction prolongée (tendance 1985-2009) ; naïf : tendance des réserves 1999-2009
val_res, traj_val = [], {}
for el, (nom, _, _, _, nom_hist) in METAUX.items():
    if not nom_hist:
        continue
    hc = historique(nom_hist)
    Rh = pd.Series(hc.reserves.values * en_tonnes(hc), index=hc.annee_donnees.values)
    am = pd.Series(hc.au_moins.values.astype(bool), index=hc.annee_donnees.values)
    s = serie_extraction(el)
    ext_9909 = s.loc[2000:2009].sum()
    ajouts_9909 = Rh[2009] - Rh[1999] + ext_9909          # ajouts bruts 1999-2009
    ajouts = ajouts_9909 / 10
    ext = prolonger(s, 1999 if el == "Pd" else 1985, 2009, 2024)
    h, _ = taux(Rh.loc[1999:2009])
    k = ajouts_9909 / ext_9909                             # ajouts / extraction 1999-2009
    # r : bilan avec ajouts constants (le modèle) ; rp : variante avec ajouts proportionnels.
    r, rp, traj, trajp = Rh[2009], Rh[2009], {2009: Rh[2009]}, {2009: Rh[2009]}
    for t in range(2010, 2025):
        r += ajouts - ext[t]
        rp += (k - 1) * ext[t]       # variante : ajouts proportionnels à l'extraction
        traj[t], trajp[t] = r, rp
    traj_val[nom] = (Rh, traj, {t: Rh[2009] * (1 + h) ** (t - 2009) for t in range(2009, 2025)}, trajp)
    for y in (2014, 2019, 2024):
        val_res.append({"metal": nom, "annee": y, "predit_t": round(traj[y]), "reel_t": Rh[y],
                        "erreur_bilan": traj[y] / Rh[y] - 1, "erreur_ajouts_proportionnels": trajp[y] / Rh[y] - 1,
                        "erreur_tendance_reserves": Rh[2009] * (1 + h) ** (y - 2009) / Rh[y] - 1, "reel_au_moins": bool(am[y])})
val_res = pd.DataFrame(val_res)
print("\n4 bis. Validation — extraction cumulée 2005-2024 prédite en 2004 :")
print(val_ext.round(3).to_string(index=False))
print("Validation — réserves prédites en 2009 :")
print(val_res.round(3).to_string(index=False))
res["validation_extraction"] = val_ext.to_dict(orient="records")
res["validation_reserves"] = val_res.to_dict(orient="records")

# =====================================================================================
# Figures
# =====================================================================================
# Une couleur par scénario, dans l'ordre de SCEN.
COUL = ["#9aa4ad", "#8fb6f0", "#4f8ee6", "#1c4fa3", "#c27a2a"]

# A. combien de puces : supercalculateurs et ventes
fig, ax = plt.subplots(figsize=(8.5, 4))
x = clusters.loc[2010:2024]
ax.bar(x.index - .2, x.values, width=.4, color="#9aa4ad", label="puces des supercalculateurs recensés")
ax.bar(ventes.index + .2, ventes.values, width=.4, color="#2a6fdb", label="puces d'IA vendues (toutes marques)")
tt = np.arange(2014, 2025)
# Droite de tendance : la même régression du logarithme que dans taux().
b, a0 = np.polyfit(clusters.loc[2014:2024].index, np.log(clusters.loc[2014:2024].values), 1)
ax.plot(tt, np.exp(a0 + b * tt), color="black", ls="--", label=f"tendance des supercalculateurs : +{r_puces:.0%}/an")
ax.set(yscale="log", ylabel="puces par an (échelle log)", title="Combien de puces d'IA chaque année (Epoch AI)")
ax.legend(fontsize=8)
sauver(fig, "gpu_1_rythme_puces.png")

# B. ventes futures selon le rythme du parc et la durée de vie
fig, ax = plt.subplots(figsize=(8.5, 4.2))
ans = np.arange(2022, 2046)
for (nom_s, coul) in zip(SCEN, COUL):
    s5 = [proj[(nom_s, DUREE)][0][t] for t in ans]
    # Bande : entre la durée de vie la plus courte et la plus longue.
    lo = [min(proj[(nom_s, L)][0][t] for L in DUREES) for t in ans]
    hi = [max(proj[(nom_s, L)][0][t] for L in DUREES) for t in ans]
    ax.plot(ans, s5, color=coul, lw=2, label=nom_s)
    ax.fill_between(ans, lo, hi, color=coul, alpha=.15)
ax.scatter(ventes.index, ventes.values, color="black", zorder=3, s=18, label="ventes mesurées")
ax.set(yscale="log", ylabel="puces produites par an (échelle log)", xlabel="année",
       title=f"Puces à produire : croissance du parc + renouvellement\n(trait : durée de vie {DUREE} ans ; bande : 3 à 9 ans)")
ax.legend(fontsize=7.5)
sauver(fig, "gpu_2_ventes_projetees.png")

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
pdl, cu = par_metal.loc["Palladium"], par_metal.loc["Cuivre"]
for nom_s, coul in zip(NOMS, COUL):
    sp = proj[(nom_s, DUREE)][0]
    ax.plot(ans, [pdl.g_par_carte * sp[t] / 1e6 / pdl.production_2024_t * 100 for t in ans], color=coul, lw=2, label=nom_s)
    ax.plot(ans, [cu.g_par_carte * sp[t] / 1e6 / cu.production_2024_t * 100 for t in ans], color=coul, lw=1, ls=":")
ax.axhline(100, color="black", lw=.8, ls="--")
ax.text(2024.5, 130, "toute la production mondiale de 2024", fontsize=8)
ax.set(yscale="log", ylim=(1e-3, 1e3), xlabel="année", ylabel="% de la production mondiale de 2024",
       title="Palladium (trait plein) et cuivre (pointillé) selon les 5 scénarios")
ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda val, _: f"{val:g} %"))
ax.legend(fontsize=7, loc="lower right")
sauver(fig, "gpu_3_part_production.png")

# D. années avant épuisement
noms_col = ["sans GPU"] + NOMS
# Métaux sans historique des réserves : pas de calcul « avec ajouts » possible.
sans_decouv = set(m.loc[m.ajouts_moyens_t_an.isna(), "metal"])
# Métaux triés selon le scénario du rythme historique.
ordre = tab_f[NOMS[3]].astype(float).sort_values(ascending=False).index
yy = np.arange(len(ordre))
fig, axs = plt.subplots(1, 2, figsize=(14, 6.5), sharey=True)
for ax, tab, titre in [(axs[0], tab_f, "Sans ajouts : réserves connues fin 2025"),
                       (axs[1], tab_d, "Avec ajouts au rythme moyen 1999-2025")]:
    for k, (nom_s, coul) in enumerate(zip(noms_col, ["#d9dde1"] + COUL)):
        # None = pas épuisé avant 300 ans : on dessine une barre à 300.
        val = tab.loc[ordre, nom_s].astype(float).fillna(300)
        if tab is tab_d:
            val[np.array([mt in sans_decouv for mt in ordre])] = 0
        # Une barre par scénario, décalée verticalement autour de la ligne du métal.
        ax.barh(yy + (2.5 - k) * .13, val.clip(upper=300), height=.13, color=coul, label=nom_s)
    if tab is tab_d:
        for yi, mt in zip(yy, ordre):
            if mt in sans_decouv:
                ax.text(5, yi, "pas d'historique des réserves", va="center", fontsize=8, color="#555")
    ax.set_yticks(yy)
    ax.set_yticklabels(ordre)
    ax.set(xlim=(0, 310), xlabel="années avant épuisement (barre à 300 = plus de 300 ans)", title=titre)
axs[0].legend(fontsize=7.5, title=f"parc de puces (durée de vie {DUREE} ans)", title_fontsize=8, loc="upper right")
sauver(fig, "gpu_4_epuisement.png")

# E. l'essentiel : les quatre métaux sensibles aux GPU, une barre par scénario
tab_p = tab_d.copy()
for mt in METAUX_S4:
    tab_p.loc[mt] = princ.set_index("metal").loc[mt, ["sans GPU"] + NOMS]
SENSIBLES = [("Palladium", tab_p, "découvertes proportionnelles"), ("Cuivre", tab_p, "découvertes proportionnelles"),
             ("Argent", tab_d, "ajouts constants"), ("Étain", tab_d, "ajouts constants")]
cols = ["sans GPU", NOMS[0], NOMS[4], NOMS[1], NOMS[2], NOMS[3]]
etiq = ["sans GPU", "1. parc stable", "5. courbe en S", "2. +15 %/an", f"3. +{r_recent:.0%}/an (récent)",
        f"4. +{r_puces:.0%}/an (historique)"]
coul5 = ["#d9dde1", "#9aa4ad", "#c27a2a", "#8fb6f0", "#4f8ee6", "#1c4fa3"]
fig, axs = plt.subplots(1, 4, figsize=(15, 4.6), sharey=True)
for ax, (mt, tab, quoi) in zip(axs, SENSIBLES):
    vals = [tab.loc[mt, c] for c in cols]
    # Barres coupées à 150 ans pour garder une échelle lisible ; le texte donne la vraie valeur.
    hauteur = [150 if pd.isna(v_) else min(float(v_), 150) for v_ in vals]
    ax.barh(range(len(cols))[::-1], hauteur, color=coul5)
    for yi, v_ in zip(range(len(cols))[::-1], vals):
        txt = " plus de 300 ans" if pd.isna(v_) else f" {int(v_)} ans (vers {2025 + int(v_)})"
        ax.text(min(150, 150 if pd.isna(v_) else float(v_)), yi, txt, va="center", fontsize=8)
    ax.set(xlim=(0, 230), title=f"{mt}\n({quoi})", xlabel="années avant épuisement")
    ax.set_yticks(range(len(cols))[::-1]); ax.set_yticklabels(etiq)
fig.suptitle("Dans combien d'années les réserves seraient épuisées (bilan annuel, durée de vie des puces 5 ans)", y=1.0)
fig.tight_layout(); fig.savefig(F / "gpu_5_epuisement_essentiel.png", bbox_inches="tight"); plt.close(fig)

# F. évolution des réserves : passé (éditions USGS) et bilan annuel futur
fig, axs = plt.subplots(1, 4, figsize=(16, 4.4))
for ax, (mt, _, _) in zip(axs, SENSIBLES):
    x = par_metal.loc[mt]
    ta = table_ajouts[table_ajouts.minerai == NOM_HIST[mt]]
    # Unité de l'axe : millions de tonnes pour les gros stocks, milliers sinon.
    ech, unite = (1e6, "millions de t") if x.reserves_t > 1e7 else (1e3, "milliers de t")
    ans_h = [int(p_[:4]) for p_ in ta.periode] + [2025]
    ax.plot(ans_h, (list(ta.reserves_debut_t) + [ta.reserves_fin_t.iat[-1]]) / np.array(ech), "o-", color="black",
            ms=4, label="réserves restantes (éditions USGS)")
    for nom_s, coul, vp in [("sans GPU", "#d9dde1", SANS_PUCE)] + [(n_, c_, proj[(n_, DUREE)][0]) for n_, c_ in zip(NOMS, COUL)]:
        tr = principal(mt, vp)[1] if mt in METAUX_S4 else bilan(x, vp, x.ajouts_moyens_t_an)[1]
        traj = np.maximum(tr[:101], 0) / ech
        ax.plot(range(2025, 2025 + len(traj)), traj, color=coul, lw=2.4 if nom_s == "sans GPU" else 1.6, label=nom_s)
    traj = np.maximum(bilan(x, SANS_PUCE)[1][:101], 0) / ech
    ax.plot(range(2025, 2025 + len(traj)), traj, color="#555", ls="--", lw=1, label="sans GPU et sans ajouts")
    ax.set(xlim=(1995, 2125), ylim=(0, None), ylabel=f"réserves ({unite})",
           title=mt + (" (tous les platinoïdes)" if mt == "Palladium" else "")
           + ("\ndécouvertes proportionnelles, plafonnées" if mt in METAUX_S4 else "\najouts constants (moyenne 1999-2025)"))
axs[0].legend(fontsize=6.5, loc="lower left")
fig.suptitle(f"Réserves restantes : passé (USGS) et bilan annuel futur (durée de vie des puces {DUREE} ans)", y=1.0)
fig.tight_layout(); fig.savefig(F / "gpu_6_bilan_reserves.png", bbox_inches="tight"); plt.close(fig)

# G. validation sur le passé
# En haut : le cuivre en détail ; en bas : tous les métaux.
fig, axs = plt.subplots(2, 2, figsize=(14, 9))
ax = axs[0, 0]
sc = serie_extraction("Cu")
ax.plot(sc.loc[1980:2024].index, sc.loc[1980:2024] / 1e6, "o-", ms=3, color="black",
        label="extraction réelle (Our World in Data)")
pc = prolonger(sc, 1980, 2004, 2024)
ax.plot(list(pc), np.array(list(pc.values())) / 1e6, color="#c27a2a", lw=2, label="prédite en 2004 (tendance 1980-2004)")
ax.plot([2004, 2024], [sc.loc[2004] / 1e6] * 2, color="#9aa4ad", ls="--", label="naïf : niveau de 2004 constant")
ax.axvspan(1980, 2004, color="#eee")
ax.text(1981, ax.get_ylim()[1] * .92, "données d'apprentissage", fontsize=8)
ax.set(ylabel="millions de t par an", title="Test 1 — extraction de cuivre prédite en 2004")
ax.legend(fontsize=8)
ax = axs[0, 1]
Rh, tb, tt, tp = traj_val["Cuivre"]
ax.plot(Rh.index, Rh.values / 1e6, "o-", color="black", label="réserves publiées (USGS)")
ax.plot(list(tp), np.array(list(tp.values())) / 1e6, color="#c27a2a", lw=2.2,
        label="modèle : découvertes proportionnelles à l'extraction")
ax.plot(list(tb), np.array(list(tb.values())) / 1e6, color="#2a6fdb", lw=1.6, label="variante : ajouts constants")
ax.plot(list(tt), np.array(list(tt.values())) / 1e6, color="#9aa4ad", ls="--", label="naïf : tendance des réserves")
ax.axvspan(1999, 2009, color="#eee")
ax.set(ylabel="millions de t", title="Test 2 — réserves de cuivre prédites en 2009")
ax.legend(fontsize=8)
ax = axs[1, 0]
err = val_ext.set_index("metal").sort_values("erreur_modele")
yy = np.arange(len(err))
ax.barh(yy + .2, err.erreur_modele * 100, height=.4, color="#c27a2a", label="tendance (méthode du modèle)")
ax.barh(yy - .2, err.erreur_naive_constante * 100, height=.4, color="#9aa4ad", label="naïf : niveau constant")
ax.set_yticks(yy)
ax.set_yticklabels(err.index)
ax.axvline(0, color="black", lw=.8)
ax.set(xlabel="erreur sur l'extraction cumulée 2005-2024 (%)", title="Test 1 — tous les métaux")
ax.legend(fontsize=8)
ax = axs[1, 1]
v = val_res[val_res.annee == 2024].set_index("metal").sort_values("erreur_ajouts_proportionnels")
yy = np.arange(len(v))
for dy, c_, coul, lab in [(.27, "erreur_ajouts_proportionnels", "#c27a2a", "modèle : découvertes proportionnelles"),
                          (0, "erreur_bilan", "#2a6fdb", "variante : ajouts constants"),
                          (-.27, "erreur_tendance_reserves", "#9aa4ad", "naïf : tendance des réserves")]:
    ax.barh(yy + dy, v[c_] * 100, height=.27, color=coul, label=lab)
ax.set_yticks(yy); ax.set_yticklabels([m_ + (" (≥)" if v.loc[m_, "reel_au_moins"] else "") for m_ in v.index])
ax.axvline(0, color="black", lw=.8)
ax.set(xlabel="erreur sur les réserves de 2024 (%)", title="Test 2 — tous les métaux (≥ : réserve publiée = minimum)")
ax.legend(fontsize=8)
fig.suptitle("Validation sur le passé : la méthode appliquée avant de connaître la réponse", y=1.0)
sauver(fig, "gpu_7_validation.png", bbox_inches="tight")

# H. séance 4 : les trois versions du modèle, pour le cuivre et le palladium
VERSIONS = [("modèle principal : découvertes proportionnelles, plafonnées", "#c27a2a"),
            ("test 1 : ajouts constants (moyenne 1999-2025)", "#2a6fdb"),
            ("test 2 : extraction hors IA constante", "#5aa469")]
COLS_S4 = ["sans GPU", NOMS[1], NOMS[2], NOMS[3]]
ETIQ_S4 = ["sans GPU", "+15 %/an", f"+{r_recent:.0%}/an (récent)", f"+{r_puces:.0%}/an (historique)"]
fig, axs = plt.subplots(1, 2, figsize=(14, 4.6), sharey=True)
for ax, mt in zip(axs, METAUX_S4):
    vals = [[princ.set_index("metal").loc[mt, c] for c in COLS_S4],
            [tab_d.loc[mt, c] for c in COLS_S4],
            [test2.set_index("metal").loc[mt, c] for c in COLS_S4]]
    yy = np.arange(len(COLS_S4))[::-1]
    for k_, ((nom_v, coul), v_) in enumerate(zip(VERSIONS, vals)):
        # None = pas épuisé avant 300 ans : barre à 300.
        hauteur = [300 if pd.isna(a) else min(float(a), 300) for a in v_]
        ax.barh(yy + (1 - k_) * .27, hauteur, height=.27, color=coul, label=nom_v)
        for yi, a, h in zip(yy + (1 - k_) * .27, v_, hauteur):
            ax.text(h, yi, " plus de 300" if pd.isna(a) else f" {int(a)}", va="center", fontsize=7.5)
    ax.set_yticks(yy)
    ax.set_yticklabels(ETIQ_S4)
    ax.set(xlim=(0, 340), xlabel="années avant épuisement (barre à 300 = plus de 300 ans)",
           title=mt + (" (tous les platinoïdes)" if mt == "Palladium" else ""))
axs[0].legend(fontsize=8, loc="lower right")
fig.suptitle(f"Trois façons de compter : la durée au rythme récent change peu (durée de vie {DUREE} ans)", y=1.0)
sauver(fig, "gpu_8_robustesse.png", bbox_inches="tight")

# I. les courbes qui se croisent : demande des puces contre extraction minière du reste de l'économie
#    (palladium seul : 190 t en 2025, croissance des platinoïdes ; cuivre : 23 Mt, +2,4 %/an)
# Pour chaque scénario : première année où les puces demandent autant que tout le reste de l'économie.
croisements = {}
fig, axs = plt.subplots(1, 2, figsize=(14, 5.2))
ans = np.arange(2024, 2101)
LIM_Y = {"Cuivre": (1e3, 1e10), "Palladium": (0.1, 1e5)}
for ax, mt in zip(axs, METAUX_S4):
    x = par_metal.loc[mt]

    # Extraction hors puces : niveau de 2025, puis croissance historique de l'extraction.
    # x=x fige le métal de cette itération dans la fonction.
    def mines(t, x=x):
        return (x.production_2025_t - x.g_par_carte * proj[(NOMS[0], DUREE)][0][2025] / 1e6) \
            * (1 + x.croissance_extraction) ** (t - 2025)
    ax.plot(ans, [mines(t) for t in ans], color="black", lw=2.6,
            label=f"extraction minière hors IA (+{x.croissance_extraction:.1%}/an)".replace(".", ","))
    croisements[mt] = {}
    for nom_s, coul in zip(NOMS, COUL):
        sp = proj[(nom_s, DUREE)][0]
        dem = [x.g_par_carte * sp[t] / 1e6 for t in ans]
        ax.plot(ans, dem, color=coul, lw=1.8, label=nom_s)
        # Première année où la courbe des puces passe au-dessus de celle des mines (None si jamais avant 2100).
        an_x = next((int(t) for t, d in zip(ans, dem) if d >= mines(t)), None)
        croisements[mt][nom_s] = an_x
        if an_x:
            ax.scatter([an_x], [mines(an_x)], s=70, color=coul, edgecolor="black", zorder=4)
            ax.annotate(str(an_x), (an_x, mines(an_x)), xytext=(-6, 10), textcoords="offset points",
                        fontsize=9, fontweight="bold", color=coul, ha="right")
    ax.set(yscale="log", xlim=(2024, 2100), ylim=LIM_Y[mt], xlabel="année", ylabel="tonnes par an (échelle log)",
           title=mt + (" (palladium seul)" if mt == "Palladium" else ""))
axs[0].legend(fontsize=7, loc="lower right")
fig.suptitle(f"Quand les puces d'IA demanderaient autant de métal que tout le reste de l'économie (durée de vie {DUREE} ans)",
             y=1.0)
sauver(fig, "gpu_9_croisement.png", bbox_inches="tight")
res["croisement_puces_mines"] = croisements
print("\nAnnée où la demande des puces dépasse l'extraction hors IA :", json.dumps(croisements, ensure_ascii=False))

# default=str : écrit en texte ce que json ne sait pas écrire (types numpy...).
(R / "gpu_minerais.json").write_text(json.dumps(res, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
print("\nFigures dans figures/gpu_*.png, chiffres dans resultats/gpu_minerais.json")
