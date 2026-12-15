# Analyse : les minerais des GPU

Question : **au rythme actuel de l'IA, les métaux contenus dans les GPU risquent-ils de s'épuiser, et dans combien de
temps ?** On ne regarde que le matériel (les puces d'IA), pas les bâtiments.

On compte **toutes les puces produites** : celles qui agrandissent le parc et celles qui **remplacent** les puces
usées (une puce installée en 2020 sera remplacée vers 2025).

Tout se refait avec une commande, depuis la racine du dépôt :

```
python code/gpu_minerais.py
```

Le script lit uniquement `donnees/`, écrit les figures dans `figures/` (fichiers `gpu_*.png`) et tous les chiffres dans
`resultats/gpu_minerais.json`. Bibliothèques : pandas, numpy, matplotlib, pyarrow.

## 1. La chaîne de calcul

```
 Epoch AI, ventes de puces d'IA          Epoch AI, supercalculateurs          Durée de vie des puces
 (2022-2025, toutes marques)             (rythme sur 2014-2024)                (Epoch AI : 5 ans ; 3 et 9 testés)
          |                                       |                                       |
          +------------------> PARC DE PUCES EN SERVICE <-------------------------------+
                               puces à produire chaque année = agrandissement du parc + remplacement des puces usées
                                                  |
 Falk et al. : grammes de chaque métal dans une A100
                                                  v
                               TONNES DE MÉTAL DEMANDÉES CHAQUE ANNÉE
                                                  |
 USGS 2026, Our World in Data                     v
 (production, réserves, croissance)  --->  PART DE LA PRODUCTION MONDIALE
 Anciennes éditions USGS + extraction  --->  AJOUTS AUX RÉSERVES (découvertes, réévaluations) par an
                                                  v
                     BILAN ANNUEL : réserves(t) = réserves(t-1) + ajouts - extraction (reste du monde + GPU)
                                --->  ÉVOLUTION DES RÉSERVES ET ANNÉE OÙ ELLES TOMBENT À ZÉRO
```

## 2. Les données utilisées

| Fichier | Source | Ce qu'on en prend |
| --- | --- | --- |
| `donnees/epoch_ventes_puces/ai_chip_sales_timelines_by_chip.csv` | Epoch AI, [Data on AI chip sales](https://epoch.ai/data/ai-chip-sales) (CC BY 4.0) | Nombre de puces d'IA vendues par trimestre et par modèle (NVIDIA depuis 2022, Google depuis 2023, AMD, Amazon, Huawei depuis 2024), avec un intervalle à 90 % |
| `donnees/epoch_gpu_clusters.csv` | Epoch AI, GPU Clusters (CC BY 4.0) | Puces des 482 supercalculateurs d'IA recensés, par année de mise en service (2010-2024) : sert au rythme sur 10 ans |
| `donnees/duree_de_vie/sources_duree_de_vie.csv` | Epoch AI, études de pannes, rapports annuels | Durée de vie des puces : 5 ans retenus, 3 et 9 ans testés |
| `donnees/composition/composition_a100_total.csv` | Falk et al. 2025, *More than Carbon*, [arXiv 2509.00093](https://arxiv.org/abs/2509.00093), [dépôt](https://github.com/sophia-falk/more-than-carbon) (CC BY-SA 4.0) | Grammes de 34 éléments dans une carte NVIDIA A100, mesurés en laboratoire |
| `donnees/usgs_mcs2026_commodities.csv` | USGS, Mineral Commodity Summaries 2026 (domaine public) | Production minière mondiale 2024 et 2025, réserves mondiales 2025 |
| `donnees/owid_minerals.parquet` | Our World in Data, d'après USGS et BGS (CC BY 4.0) | Production minière mondiale par année : croissance de l'extraction 2000-2024, et extraction cumulée entre deux éditions USGS |
| `donnees/usgs_reserves_historique.csv` | Six éditions des rapports USGS (`donnees/usgs_mcs_anciens/`, 2000 à 2025), recopiées à la main | Réserves **restantes** annoncées à chaque édition, pour 9 métaux et les platinoïdes (production = platine + palladium) ; colonne `au_moins` quand l'USGS écrit « > » |

**Vérification des réserves historiques** : les 60 valeurs de `usgs_reserves_historique.csv` ont été relues dans les PDF
(ligne « World total » de chaque tableau). Toutes correspondent. Un seul piège de lecture : dans l'édition 2000, l'or
s'affiche « 849,000 » parce que l'appel de note 8 est collé au chiffre ; la somme des pays donne bien 49 000 t. Même
chose pour la Russie dans les platinoïdes 2025 (« 1016,000,000 » = note 10 + 16 000 000 kg).

On garde les 10 métaux de l'A100 qui ont à la fois une production et des réserves : cuivre, étain, nickel, zinc, plomb,
argent, palladium, antimoine, or, cobalt.

**Pourquoi deux bases Epoch AI ?** Les ventes comptent **toutes** les puces (7,7 millions en 2024), alors que les
supercalculateurs recensés n'en contiennent que 846 000 (9 fois moins). Mais les ventes ne commencent qu'en 2022 et
ajoutent des marques en route (AMD, Amazon, Huawei en 2024) : leur croissance est gonflée. On prend donc **le niveau dans
les ventes** et **le rythme dans les supercalculateurs** (10 ans de recul).

## 3. Les modèles

| Modèle | Sur quelle base | Pour obtenir quoi |
| --- | --- | --- |
| **Régression log-linéaire** : droite ajustée sur le logarithme d'une quantité en fonction de l'année ; la pente b donne la croissance annuelle `exp(b) − 1` | Supercalculateurs (puces), Our World in Data (extraction) | Rythme des puces, croissance de l'extraction |
| **Table d'évolution des réserves** : ajouts = réserves(fin) − réserves(début) + extraction entre les deux | Anciennes éditions USGS, Our World in Data | Ce qui a été ajouté aux réserves chaque année depuis 1999 (découvertes et réévaluations) |
| **Robustesse** : la même régression sur plusieurs périodes, et un contrôle sur les ventes | Supercalculateurs, ventes | Vérifier que le rythme ne dépend pas de la période |
| **Modèle stock-flux** (parc de puces avec durée de vie) | Ventes, rythme, durée de vie | Le nombre de puces à produire chaque année, remplacements compris |
| **Cinq scénarios de croissance du parc**, dont une **courbe en S** (croissance qui diminue chaque année) | Ventes, supercalculateurs | Une fourchette de résultats plutôt qu'un seul chiffre extrapolé |
| **Calcul direct** (multiplication, division) | Falk × puces, puis USGS | Tonnes de métal, part de la production mondiale |
| **Validation sur le passé** : la même méthode appliquée en 2004 (extraction) et en 2009 (réserves), comparée à la réalité | Our World in Data, anciennes éditions USGS | L'erreur de la méthode sur 15 à 20 ans, et laquelle des hypothèses sur les ajouts colle le mieux |
| **Bilan annuel des réserves** (simulation année par année) : réserves(t) = réserves(t−1) + ajouts − extraction. **Cuivre et palladium (modèle principal)** : ajouts = k × extraction hors IA, plafonnés par les ressources USGS (section 5.7) ; autres métaux : ajouts constants (moyenne 1999-2025) | Tout ensemble, USGS 2025 (ressources mondiales) | Courbe des réserves dans le temps et année où elles tombent à zéro, selon le rythme des puces et la durée de vie |
| **Tests de robustesse** (cuivre et palladium) : ajouts constants (ancien modèle) ; extraction hors IA constante | Table des ajouts | Vérifier que la conclusion ne dépend pas des hypothèses |

## 4. Ce qu'il faut faire sur chaque base

Dans tous les extraits : `import numpy as np, pandas as pd`, et les fichiers sont dans `donnees/`.

### Étape A : ventes de puces (`epoch_ventes_puces/ai_chip_sales_timelines_by_chip.csv`)

1. **Charger** ; colonnes utiles : `Start date` (début du trimestre), `Chip manufacturer`, `Number of Units` et ses
   bornes `Number of Units (5th percentile)` et `(95th percentile)`.
2. **Agréger** : somme des puces par année.
3. **Ne garder que 2022-2025** : 2026 est incomplet (données jusqu'à septembre).
   ```python
   v = pd.read_csv("donnees/epoch_ventes_puces/ai_chip_sales_timelines_by_chip.csv")
   v["an"] = pd.to_datetime(v["Start date"]).dt.year
   ventes = v.groupby("an")["Number of Units"].sum().loc[2022:2025]
   # attendu : 2022 ≈ 0,94 M ; 2023 ≈ 2,3 M ; 2024 ≈ 7,7 M ; 2025 ≈ 9,6 M
   ```
4. **Contrôles** : croissance des ventes 2022-2025 (+127 %/an, gonflée par les marques ajoutées), NVIDIA seule (+84 %/an),
   2024 → 2025 (+24 %).

### Étape B : supercalculateurs (`epoch_gpu_clusters.csv`), le rythme sur 10 ans

1. **Charger** et garder `First Operational Date` et `Chip quantity (primary)` ; convertir la date en année, le nombre
   de puces en nombre (enlever les virgules), enlever les lignes vides.
2. **Agréger** : somme des puces par année de mise en service.
3. **Modèle : régression log-linéaire** sur 2014-2024 :
   ```python
   g = pd.read_csv("donnees/epoch_gpu_clusters.csv", low_memory=False)
   g["annee"] = pd.to_datetime(g["First Operational Date"], errors="coerce").dt.year
   g["puces"] = pd.to_numeric(g["Chip quantity (primary)"].astype(str).str.replace(",", ""), errors="coerce")
   an = g.dropna(subset=["annee", "puces"]).groupby("annee").puces.sum()
   x = an.loc[2014:2024]
   b, a = np.polyfit(x.index, np.log(x.values), 1)
   croissance = np.exp(b) - 1          # attendu : environ 0,60 (+60 %/an), R² environ 0,88
   ```
4. **Robustesse** : refaire sur 2012-2024, 2016-2024, 2018-2024, 2020-2024 (attendu : 48 à 60 %).

### Étape C : le parc de puces et le renouvellement (modèle stock-flux)

1. **Ventes passées** : 2022-2025 mesurées (étape A) ; avant 2022, reconstituées en remontant au rythme de l'étape B
   (`ventes(a) = ventes(2022) / 1,6^(2022 − a)`, depuis 2005).
2. **Durée de vie** : loi normale de moyenne L (5 ans retenus ; 3 et 9 testés) et d'écart-type 1,5 an, comme Epoch AI.
   La part d'une génération retirée à l'âge k est `F(k) − F(k − 1)`, où F est la fonction de répartition de la loi
   normale.
3. **Parc fin 2025** = somme des ventes passées × part encore en service.
4. **Projection** : le parc grandit de r(t) l'année t et :
   ```
   parc(t)             = parc(t − 1) × (1 + r(t))
   puces à produire(t) = parc(t) − parc(t − 1)   +   puces retirées en t
                         (agrandissement)             (remplacement)
   ```
5. **Les cinq scénarios** pour r(t) :

   | Scénario | r(t) | D'où vient l'hypothèse |
   | --- | --- | --- |
   | 1. Parc stable | 0 | Cas limite : on ne fait que remplacer les puces usées |
   | 2. Ralentissement fort | +15 %/an | Hypothèse : croissance d'un marché déjà installé |
   | 3. Rythme récent | **+24 %/an** | **Mesuré** : ventes 2024 → 2025 (étape A) |
   | 4. Rythme historique | **+60 %/an** | **Mesuré** : supercalculateurs 2014-2024 (étape B) ; borne haute « si rien ne change » |
   | 5. Courbe en S | `0,60 × exp(−(t − 2025) / τ)`, τ = 5 ans (3 et 8 testés) | Hypothèse : la croissance part du rythme historique puis ralentit ; +49 % en 2026, +22 % en 2030, +8 % en 2035, +3 % en 2040 |

6. Attendu : parc fin 2025 environ **21 millions** de puces (19 à 22 selon L) ; si le parc arrête de grandir, il faut
   quand même produire en moyenne **3,7 millions de puces par an** pour le renouveler (2,1 à 4,7 selon L).

Remarque : dans les scénarios 1 à 3, les puces à produire baissent d'abord en 2026. Les puces à remplacer cette
année-là sont celles installées vers 2021, peu nombreuses ; les grosses générations de 2024-2025 ne seront à remplacer
que vers 2029-2030.

### Étape D : composition de l'A100 (`composition/composition_a100_total.csv`)

1. **Charger** : `element` (symbole chimique), `grammes_par_carte`.
2. **Garder** Cu, Sn, Ni, Zn, Pb, Ag, Pd, Sb, Au, Co.
3. **Calcul direct** : tonnes de métal = `grammes_par_carte × puces / 1 000 000`.
   Attendu pour les ventes 2024 : cuivre environ 10 650 t, étain 157 t, palladium 1,55 t.

### Étape E : USGS 2026 (`usgs_mcs2026_commodities.csv`), production et réserves

1. **Charger** avec `encoding="latin-1"` et garder les lignes dont `Country` contient « World ».
2. **Pour chaque métal** (`Commodity` : Copper, Tin, Nickel, Zinc, Lead, Silver, Palladium, Antimony, Gold, Cobalt) :
   - production 2024 et 2025 : `Statistics == "Production"`, `Statistics_detail == "Mine production: rounded"`
     (palladium : `"Mine production: Palladium, rounded"`) ;
   - réserves 2025 : `Statistics == "Reserves"`, `Statistics_detail == "Reserves: rounded"` (palladium : ligne
     `Platinum-Group Metals`, `"PGM reserves: rounded"`).
   - palladium seulement : l'USGS ne donne pas de réserves de palladium seul, mais de tous les platinoïdes. Pour le
     bilan, on prend donc aussi l'extraction de tous les platinoïdes : palladium + platine
     (`Commodity == "Platinum"`, `"Mine production: Platinum, rounded"`), soit 360 t en 2025.
3. **Nettoyer** : enlever les virgules et le signe « > » (noter que la valeur est un minimum) ; convertir en tonnes
   (`thousand metric tons` × 1 000, `kilograms` / 1 000).
4. **Calcul direct** : part des GPU = tonnes (étape D) / production 2024. Attendu : palladium 0,72 %, cuivre 0,046 %.

### Étape F : Our World in Data (`owid_minerals.parquet`) et anciennes éditions USGS (`usgs_reserves_historique.csv`)

1. **Croissance de l'extraction** : garder `country == "World"`, colonne `production_<métal>_mine_tonnes` ;
   **régression log-linéaire** sur 2000-2024. Attendu pour le cuivre : +2,4 %/an. Platinoïdes : Our World in Data n'a le
   palladium que depuis 2020, on fait donc la régression sur la production platine + palladium des six éditions USGS
   (1999-2024) : +0,7 %/an.
2. **Ce que sont les réserves USGS** : ce sont des réserves **restantes**. Chaque édition donne ce qui reste dans le sol
   à la fin de l'année, ce qui a déjà été extrait est retiré. Si les réserves du cuivre passent de 340 à 980 millions de
   tonnes entre 1999 et 2024 alors qu'on en a extrait 442 millions, c'est qu'on en a **ajouté** 1 082 millions.
3. **Table d'évolution des réserves** (`resultats/reserves_ajouts.csv`), pour chaque métal et chaque période entre deux
   éditions (1999, 2004, 2009, 2014, 2019, 2024, puis 2025 d'après l'USGS 2026) :

   ```
   ajouts = réserves(fin) − réserves(début) + extraction cumulée entre les deux
   ```

   L'extraction cumulée vient d'Our World in Data, année par année (chiffres révisés de l'USGS et du BGS) ; pour
   2025 et pour les platinoïdes, de l'USGS (interpolation linéaire entre deux éditions). Les « ajouts » ne sont pas
   seulement des découvertes : ils comprennent les gisements devenus rentables (prix, techniques) et les révisions de
   chaque pays.
4. **Ajouts moyens par an** = somme des ajouts de 1999 à 2025 / 26 ans = (réserves 2025 − réserves 1999 + extraction
   1999-2025) / 26. Attendu pour le cuivre : 42,5 millions de tonnes par an.

### Étape G : le bilan annuel des réserves (tout ensemble)

Pour chaque métal, chaque scénario et chaque durée de vie L :

```python
def bilan(R0, P0, g_ext, gpu, ajouts=0.0):
    # R0 = réserves restantes fin 2025 (E), P0 = extraction 2025 (E), g_ext = croissance de l'extraction (F),
    # gpu(t) = tonnes de métal des puces à produire l'année t (C x D), ajouts = ajouts moyens par an (F) ou 0
    reste = P0 - gpu(2025)            # extraction pour tout le reste de l'économie
    R = R0
    for n in range(1, 301):
        R = R + ajouts - reste * (1 + g_ext) ** n - gpu(2025 + n)
        if R <= 0:
            return n                  # années avant épuisement (n = 1 pour 2026)
    return None                       # plus de 300 ans
```

Trois hypothèses sur les ajouts : **aucun** (on ne trouve plus rien), **moyens** (le rythme moyen de 1999-2025
continue, en tonnes par an : hypothèse du premier modèle, gardée pour les métaux autres que le cuivre et le palladium)
et **récents** (rythme 2019-2025, test de sensibilité).

Pour le **cuivre et le palladium**, le modèle principal remplace les ajouts constants par des découvertes
proportionnelles à l'extraction hors IA (`k × extraction`), plafonnées par les ressources mondiales USGS : fonction
`bilan_plafonne`, section 5.7.

## 5. Les résultats

### 5.1 Combien de puces

| Année | Puces vendues (toutes marques) | dont NVIDIA | dont Google (TPU) | Puces des supercalculateurs recensés |
| --- | --- | --- | --- | --- |
| 2022 | 0,94 M | 0,83 M | 0,10 M | |
| 2023 | 2,31 M | 1,29 M | 1,02 M | |
| 2024 | **7,73 M** (5,7 à 10,5 M) | 3,84 M | 2,18 M | 0,85 M |
| 2025 | 9,58 M | 4,46 M | 2,70 M | |

Rythme des supercalculateurs (puces par an) :

| Période | Croissance | R² |
| --- | --- | --- |
| 2012-2024 | +48 % | 0,78 |
| 2014-2024 | **+60 %** | 0,88 |
| 2016-2024 | +56 % | 0,85 |
| 2018-2024 | +60 % | 0,95 |
| 2020-2024 | +58 % | 0,91 |

Contrôles sur les ventes : +84 %/an pour NVIDIA seule (2022-2025), mais seulement **+24 % entre 2024 et 2025** : le
rythme ralentit peut-être déjà. C'est pourquoi on ne garde pas un seul rythme, mais cinq scénarios (étape C).

### 5.2 Le parc et le renouvellement

| Durée de vie | Parc en service fin 2025 | Puces à produire par an si le parc arrête de grandir (moyenne 2026-2060) |
| --- | --- | --- |
| 3 ans | 19,3 M | 4,7 M |
| **5 ans (retenu)** | **21,1 M** | **3,7 M** |
| 9 ans | 22,0 M | 2,1 M |

**Même sans croissance, il faut produire environ 3,7 millions de puces par an** juste pour remplacer celles qui
s'usent, soit près de la moitié des ventes de 2024. Le renouvellement crée un **plancher** de demande en métaux.

Tant que le parc grandit vite, le remplacement pèse peu par rapport à l'agrandissement : c'est pourquoi la durée de vie
change peu les résultats (section 5.5).

### 5.3 Les puces à produire selon les cinq scénarios

| Scénario | Puces à produire en 2030 | en 2040 | Ce qui se passe |
| --- | --- | --- | --- |
| 1. Parc stable | 5,0 M | 3,7 M | On ne fait que remplacer : plancher constant |
| 2. Ralentissement fort (+15 %/an) | 11 M | 43 M | Croissance lente mais continue |
| 3. Rythme récent (+24 %/an) | 18 M | 150 M | ×16 en 15 ans |
| 4. Rythme historique (+60 %/an) | 91 M | environ 9,7 milliards | Explose : impossible à tenir, c'est une borne haute |
| 5. Courbe en S (τ = 5 ans) | 24 M | 39 M | Se stabilise vers **42 M par an** (le parc a été multiplié par environ 11) |

Courbe en S selon τ : plateau d'environ **15 M** de puces par an si la croissance ralentit vite (τ = 3 ans), **42 M**
pour τ = 5 ans, **environ 200 M** si elle ralentit lentement (τ = 8 ans).

### 5.4 Part de la production mondiale

| Métal | Tonnes (ventes 2024) | Part 2024 (intervalle) | Supercalculateurs seuls | Parc stable (plancher) |
| --- | --- | --- | --- | --- |
| **Palladium** | 1,55 | **0,72 %** (0,53 à 0,97) | 0,08 % | 0,34 % |
| Étain | 157 | 0,053 % | 0,006 % | 0,025 % |
| Cuivre | 10 653 | 0,046 % | 0,005 % | 0,022 % |
| Argent | 4,3 | 0,017 % | 0,002 % | 0,008 % |
| Or | 0,33 | 0,010 % | 0,001 % | 0,005 % |
| Nickel | 86 | 0,002 % | 0,0003 % | 0,001 % |
| Antimoine | 0,66 | 0,0006 % | < 0,0001 % | 0,0003 % |
| Plomb | 5,1 | 0,0001 % | < 0,0001 % | < 0,0001 % |
| Zinc | 9,1 | < 0,0001 % | < 0,0001 % | < 0,0001 % |
| Cobalt | 0,12 | < 0,0001 % | < 0,0001 % | < 0,0001 % |

**Année où la part des GPU atteindrait 1 %, 10 % ou 100 % de la production de 2024** (durée de vie 5 ans) :

| Scénario | Palladium (1 % / 10 % / 100 %) | Cuivre (1 % / 10 % / 100 %) |
| --- | --- | --- |
| 1. Parc stable | jamais | jamais |
| 2. +15 %/an | 2030 / 2047 / 2064 | 2050 / 2067 / 2083 |
| 3. +24 %/an | 2029 / 2039 / 2050 | 2041 / 2052 / 2062 |
| 4. +60 %/an | 2026 / 2031 / 2036 | 2032 / 2037 / 2042 |
| 5. Courbe en S | 2026 / jamais / jamais | jamais |

Avec la courbe en S (τ = 5 ans), la part des GPU se stabilise autour de **3,6 % du palladium** et **0,23 % du cuivre**
de 2024 (τ = 3 ans : 1,4 % et 0,09 % ; τ = 8 ans : 11,5 % et 0,75 % en 2040, et encore en hausse).

**Les courbes qui se croisent.** Le tableau ci-dessus compare les puces à la production **figée** de 2024. La figure
`gpu_9_croisement.png` les compare à l'extraction hors IA qui **continue d'augmenter** (+2,4 %/an pour le cuivre,
+0,7 %/an pour les platinoïdes, appliqués ici au palladium seul : 190 t en 2025). Année où les puces demanderaient
autant de métal que tout le reste de l'économie :

| Scénario | Palladium | Cuivre |
| --- | --- | --- |
| 1. Parc stable | jamais | jamais |
| 2. +15 %/an | 2064 | 2095 |
| 3. +24 %/an | **2050** | **2067** |
| 4. +60 %/an | 2036 | 2043 |
| 5. Courbe en S | jamais | jamais |

![Demande des puces contre extraction hors IA](figures/gpu_9_croisement.png)

### 5.5 Dans combien d'années les réserves seraient-elles épuisées ?

> **Changement de modèle principal (décembre 2026).** Cette section présente le bilan avec **ajouts constants** (moyenne
> 1999-2025), notre premier modèle. La validation (section 5.6) montre que des **découvertes proportionnelles à
> l'extraction**, plafonnées par les ressources USGS, prédisent mieux les réserves passées (cuivre en 2024 : −1 % au lieu
> de −24 %). Pour le **cuivre et le palladium**, c'est donc ce modèle qui est retenu (section 5.7) : au rythme récent,
> **52 ans pour le cuivre** (75 sans GPU) et **45 ans pour le palladium** (158 sans GPU). Les ajouts constants deviennent
> un test de robustesse. Les autres métaux restent aux ajouts constants (pas de plafond utilisable pour l'argent et l'étain).

#### Ce que mesure ce chiffre

On part des réserves restantes fin 2025 (USGS) et on fait **le bilan de chaque année** :

```
réserves de l'année = réserves de l'année d'avant + ajouts − extraction du reste de l'économie − extraction pour les puces d'IA
```

Le résultat est le nombre d'années, à partir de 2025, avant que les réserves tombent à zéro. On obtient aussi la
**courbe des réserves** : on voit si elles montent ou si elles baissent.

Ce n'est **pas une date de pénurie** : c'est un indicateur de tension. Il dit « à ce rythme, les réserves ne
suffiraient plus vers telle année ». Dans la réalité, on recycle, les prix montent et la demande s'adapte.

#### D'où viennent les ajouts : l'évolution passée des réserves

Les réserves USGS sont des réserves **restantes** (étape F). En ajoutant ce qui a été extrait entre deux éditions, on
retrouve ce qui a été ajouté (découvertes et réévaluations). Ajouts divisés par l'extraction de la même période
(au-dessus de 1 : les réserves ont augmenté malgré l'extraction) :

| Métal | 1999-2004 | 2004-2009 | 2009-2014 | 2014-2019 | 2019-2024 | Ajouts moyens 1999-2025 | Extraction 2025 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Cuivre | 2,88 | 1,91 | 2,86 | 2,68 | 2,01 | 42,5 Mt/an | 23 Mt |
| Nickel | 3,38 | 2,15 | 1,88 | 1,71 | 3,57 | 5,8 Mt/an | 3,9 Mt |
| Argent | 0,89 | 2,23 | 2,04 | 1,22 | 1,64 | 36 200 t/an | 26 000 t |
| Plomb | 1,19 | 1,65 | 1,34 | 1,13 | 1,27 | 5,3 Mt/an | 4,5 Mt |
| Or | 0,45 | 1,42 | 1,57 | 0,69 | 1,89 | 3 490 t/an | 3 300 t |
| Zinc | 1,66 | 0,64 | 1,46 | 1,30 | 0,67 | 13,7 Mt/an | 13 Mt |
| Cobalt | 10,87 | −0,08 | 2,14 | 0,70 | 4,88 | 410 000 t/an | 310 000 t |
| Étain | −0,22 | 0,64 | 0,44 | 0,94 | 0,66 | 222 000 t/an | 290 000 t |
| Platinoïdes (pour le palladium) | 1,00 | 1,00 | −1,76 | 2,62 | 7,40 | 560 t/an | 360 t |
| Antimoine | pas d'historique | | | | | | |

(Mt = millions de tonnes. Table complète, en tonnes, dans `resultats/reserves_ajouts.csv`.)

Ce que dit la table :
- **Cuivre, nickel, argent, plomb** : on ajoute plus qu'on n'extrait, les réserves ont augmenté. Pour le cuivre, les
  ajouts sont **stables** (de 29 à 54 Mt par an selon la période, sans tendance) : c'est pour ça que le premier modèle
  les prolongeait en tonnes par an constantes. La validation (section 5.6) a ensuite montré que des ajouts
  proportionnels à l'extraction prédisent mieux le passé : c'est le modèle principal (section 5.7).
- **Étain** : on ajoute moins qu'on n'extrait, ses réserves **baissent déjà** depuis 1999.
- **Platinoïdes** : l'USGS ne révise presque jamais ces réserves (63 000 t pour l'Afrique du Sud depuis 1999). Les
  ajouts calculés sont surtout des révisions ponctuelles (Russie). Pour le palladium, il faut donc regarder les deux
  tableaux (sans et avec ajouts).

Trois hypothèses pour le futur :
- **sans ajouts** : on ne trouve plus rien, la vision la plus pessimiste ;
- **avec ajouts moyens** (premier modèle ; encore utilisé pour les autres métaux) : on continue d'ajouter autant de
  tonnes par an qu'entre 1999 et 2025 ;
- **avec ajouts récents** (test) : le rythme de 2019-2025.

Comme l'extraction augmente chaque année et que les ajouts restent constants, les réserves de cuivre ou d'argent
**montent encore quelques années, puis baissent**.

#### L'évolution des réserves, passé et futur

![Réserves restantes : passé et bilan annuel futur](figures/gpu_6_bilan_reserves.png)

Points noirs : les réserves annoncées par l'USGS depuis 1999. Courbes : le bilan annuel futur pour chaque scénario
de croissance des puces, avec le modèle principal pour le cuivre et le palladium (découvertes proportionnelles,
plafonnées : section 5.7) et les ajouts moyens pour l'argent et l'étain. Tirets : sans GPU et sans ajouts.

#### L'essentiel : les quatre métaux sur lesquels les GPU ont un effet

![Années avant épuisement des quatre métaux sensibles](figures/gpu_5_epuisement_essentiel.png)

| Scénario de croissance des puces | Palladium | Cuivre | Argent | Étain |
| --- | --- | --- | --- | --- |
| **Sans GPU** (référence) | au moins 158 ans (vers 2183) | 75 ans (vers 2100) | 64 ans (vers 2089) | 48 ans (vers 2073) |
| 1. Parc stable (on ne fait que remplacer) | 158 ans | 75 ans | 64 ans | 48 ans |
| 5. Courbe en S (la croissance ralentit puis s'arrête) | 157 ans | 75 ans | 64 ans | 47 ans |
| 2. Ralentissement fort (+15 %/an) | 65 ans (vers 2090) | 69 ans (vers 2094) | 61 ans (vers 2086) | 45 ans (vers 2070) |
| 3. **Rythme récent mesuré (+24 %/an)** | **45 ans (vers 2070)** | **52 ans (vers 2077)** | **48 ans (vers 2073)** | **38 ans (vers 2063)** |
| 4. Rythme historique mesuré (+60 %/an) | 21 ans (vers 2046) | 24 ans (vers 2049) | 24 ans (vers 2049) | 20 ans (vers 2045) |

Palladium et cuivre : modèle principal (section 5.7). Argent et étain : ajouts moyens 1999-2025. Durée de vie des
puces : 5 ans. Avec les ajouts constants pour tous (premier modèle), voir le tableau « Avec ajouts moyens » plus bas.

**Comment le lire** :
- **Si les puces d'IA arrêtent de se multiplier** (parc stable ou courbe en S), elles ne raccourcissent pas les réserves :
  on reste au niveau sans GPU.
- **Si elles continuent au rythme récent** (+24 % par an, mesuré entre 2024 et 2025), le palladium passe à
  **45 ans** (au moins 158 sans GPU), le cuivre de 75 à **52 ans**, l'argent de 64 à **48 ans**, l'étain de 48 à
  **38 ans**.
- **Au rythme historique** (+60 % par an), tout tombe à **20 à 24 ans**. C'est une borne haute : ce rythme ferait
  demander aux puces toute la production mondiale de palladium vers 2036, ce qui est impossible.
- **Conclusion** : les GPU ne menacent ces métaux que si leur croissance continue longtemps.

#### Les autres métaux

| Métal | Sans GPU | Rythme récent (+24 %/an) | Rythme historique (+60 %/an) |
| --- | --- | --- | --- |
| Or | 50 ans | 44 ans | 24 ans |
| Plomb | 49 ans | 49 ans | 33 ans |
| Zinc | 45 ans | 45 ans | 33 ans |
| Nickel | 38 ans | 38 ans | 28 ans |
| Cobalt | 26 ans | 26 ans | 26 ans |
| Antimoine | 21 ans (sans ajouts, pas d'historique) | 21 ans | 21 ans |

Avec les ajouts moyens. Au rythme récent, les GPU ne changent presque rien pour ces métaux (l'or perd 6 ans) : leurs
réserves sont déjà limitées par le reste de l'économie (batteries, construction, électronique). Seul le rythme
historique, impossible à tenir longtemps, les raccourcit nettement.

#### Le détail complet

Données utilisées pour chaque métal :

| Métal | Réserves fin 2025 (t) | Extraction 2025 (t) | Années au rythme constant | Croissance de l'extraction | Ajouts moyens (t/an) |
| --- | --- | --- | --- | --- | --- |
| Palladium (tous platinoïdes) | au moins 76 000 | 360 (platine + palladium) | 211 | +0,7 %/an (USGS 1999-2024) | 560 |
| Étain | au moins 6 000 000 | 290 000 | 21 | +0,8 %/an | 222 000 |
| Cuivre | 980 000 000 | 23 000 000 | 43 | +2,4 %/an | 42 500 000 |
| Argent | 610 000 | 26 000 | 23 | +1,6 %/an | 36 200 |
| Or | 66 000 | 3 300 | 20 | +1,5 %/an | 3 490 |
| Nickel | au moins 140 000 000 | 3 900 000 | 36 | +4,3 %/an | 5 810 000 |
| Antimoine | au moins 2 000 000 | 110 000 | 18 | −1,2 %/an | pas d'historique |
| Plomb | 95 000 000 | 4 500 000 | 21 | +1,8 %/an | 5 330 000 |
| Zinc | 240 000 000 | 13 000 000 | 18 | +1,6 %/an | 13 700 000 |
| Cobalt | 12 000 000 | 310 000 | 39 | +7,0 %/an | 410 000 |

« Années au rythme constant » = réserves / extraction de 2025 : le calcul le plus simple, sans croissance ni ajouts.

**Sans ajouts** (années avant épuisement, durée de vie des puces 5 ans) :

| Métal | Sans GPU | 1. Parc stable | 2. +15 %/an | 3. +24 %/an | 4. +60 %/an | 5. Courbe en S |
| --- | --- | --- | --- | --- | --- | --- |
| **Palladium** | 133 | 133 | 63 | **43** | **21** | 132 |
| **Cuivre** | 30 | 30 | 30 | 29 | **21** | 30 |
| Nickel | 22 | 22 | 22 | 22 | 22 | 22 |
| Antimoine | 21 | 21 | 21 | 21 | 21 | 21 |
| Étain | 20 | 20 | 20 | 20 | 17 | 20 |
| Argent | 20 | 20 | 20 | 20 | 19 | 20 |
| Cobalt | 19 | 19 | 19 | 19 | 19 | 19 |
| Or | 18 | 18 | 18 | 18 | 17 | 18 |
| Plomb | 18 | 18 | 18 | 18 | 18 | 18 |
| Zinc | 17 | 17 | 17 | 17 | 17 | 17 |

**Avec ajouts moyens 1999-2025** (premier modèle ; pour le cuivre et le palladium, voir le modèle principal en
section 5.7) :

| Métal | Sans GPU | 1. Parc stable | 2. +15 %/an | 3. +24 %/an | 4. +60 %/an | 5. Courbe en S |
| --- | --- | --- | --- | --- | --- | --- |
| **Palladium** | 240 | 240 | 67 | **45** | **21** | 239 |
| **Cuivre** | 68 | 68 | 63 | **47** | **23** | 68 |
| **Argent** | 64 | 64 | 61 | **48** | **24** | 64 |
| Or | 50 | 50 | 49 | 44 | 24 | 50 |
| Plomb | 49 | 49 | 49 | 49 | 33 | 49 |
| **Étain** | 48 | 48 | 45 | **38** | **20** | 47 |
| Zinc | 45 | 45 | 45 | 45 | 33 | 45 |
| Nickel | 38 | 38 | 38 | 38 | 28 | 38 |
| Cobalt | 26 | 26 | 26 | 26 | 26 | 26 |

**Avec ajouts récents 2019-2025** (test) :

| Métal | Sans GPU | 1. Parc stable | 2. +15 %/an | 3. +24 %/an | 4. +60 %/an | 5. Courbe en S |
| --- | --- | --- | --- | --- | --- | --- |
| Palladium | plus de 300 | plus de 300 | 71 | 47 | 22 | plus de 300 |
| Étain | 154 | 154 | 71 | 47 | 22 | 154 |
| Or | 87 | 87 | 75 | 53 | 25 | 87 |
| Cuivre | 66 | 66 | 61 | 47 | 23 | 66 |
| Argent | 60 | 60 | 58 | 47 | 24 | 60 |
| Nickel | 53 | 53 | 53 | 52 | 30 | 53 |
| Plomb | 48 | 48 | 48 | 48 | 33 | 48 |
| Cobalt | 37 | 37 | 37 | 37 | 35 | 37 |
| Zinc | 36 | 36 | 36 | 36 | 31 | 36 |

L'étain monte à 154 ans parce que ses réserves 2024 étaient un minimum (« plus de 4,2 Mt ») remonté à 6 Mt en 2025 :
ce saut d'une seule année n'est pas un vrai rythme.

#### Ce qui a changé par rapport à la première version

La première version faisait croître les réserves de leur tendance passée (cuivre +4,3 %/an) **et** retirait
l'extraction. C'était compter l'extraction deux fois, puisque les réserves USGS sont déjà des réserves restantes : le
cuivre « avec découvertes » sortait à plus de 300 ans. Le bilan annuel corrige ce point : 68 ans sans GPU, 47 ans au
rythme récent avec des ajouts constants (75 et 52 ans avec le modèle principal, section 5.7). Pour le palladium, on
compte maintenant l'extraction de tous les platinoïdes (360 t) face à leurs réserves, au lieu du palladium seul
(190 t), ce qui doublait la durée.

#### Est-ce que ces résultats sont solides ?

- **Les trois hypothèses d'ajouts** donnent le même ordre de grandeur dès que les puces croissent : au rythme récent,
  le cuivre est à 47 ans avec ajouts moyens comme avec ajouts récents ; le palladium à 43, 45 ou 47 ans. Les ajouts
  changent surtout le cas sans GPU.
- **Durée de vie des puces** (3, 5 ou 9 ans) : deux ans d'écart au plus (rythme récent : cuivre 47 à 48 ans,
  palladium 44 à 46 ans) ; à +60 %/an, résultats identiques.
- **Vitesse de la courbe en S** (τ = 3, 5 ou 8 ans) : presque aucun écart avec le cas sans GPU (palladium : 233 ans à
  τ = 8 ans, au lieu de 240).
- **Ce qui change vraiment le résultat, c'est le rythme de croissance des puces** : c'est pour ça qu'on donne une
  fourchette de cinq scénarios plutôt qu'un seul chiffre.

### 5.6 Validation sur le passé : la méthode aurait-elle bien prédit ?

On applique la méthode **comme si on était dans le passé**, sans regarder la suite, puis on compare à ce qui s'est
vraiment passé. Les puces ne peuvent pas être testées (ventes connues seulement depuis 2022) : on teste les deux autres
pièces du modèle, l'extraction et les réserves.

![Validation sur le passé](figures/gpu_7_validation.png)

#### Test 1 : l'extraction, prédite en 2004

Comme dans le modèle : croissance par régression log-linéaire sur 25 ans (1980-2004), appliquée au niveau de 2004.
On compare l'extraction cumulée 2005-2024 prédite à la réelle (Our World in Data). Comparaison naïve : niveau de 2004
constant.

| Métal | Erreur de la méthode | Erreur naïve (niveau constant) |
| --- | --- | --- |
| Argent | +3 % | −18 % |
| Zinc | −7 % | −23 % |
| Cuivre | +10 % | −21 % |
| Étain | +13 % | +1 % |
| Or | +19 % | −16 % |
| Nickel | −20 % | −42 % |
| Plomb | −32 % | −28 % |
| Cobalt | −49 % | −54 % |
| Antimoine | +58 % | −7 % |

(Palladium : pas d'extraction des platinoïdes avant 1999 dans nos données.)

Ce qu'on en retient :
- Pour le **cuivre, l'argent et le zinc**, la méthode se trompe de **moins de 10 %** sur 20 ans, nettement mieux que
  le niveau constant.
- En moyenne, l'erreur est d'environ **±20 à 25 %** sur 20 ans : c'est l'incertitude à garder en tête sur
  l'extraction du reste de l'économie.
- **Le cobalt** montre la limite : la tendance de 1980-2004 ne pouvait pas prévoir le boom des batteries. Une tendance
  ne voit pas venir un choc de demande. C'est exactement pour ça que les puces sont traitées par des scénarios et non
  par une tendance.

#### Test 2 : les réserves, prédites en 2009

Comme dans le premier modèle : on part des réserves de 2009, on ajoute chaque année les ajouts moyens de 1999-2009 et
on retire l'extraction prolongée (tendance 1985-2009). On compare aux réserves publiées par l'USGS en 2014, 2019 et 2024.
Deux comparaisons : des ajouts **proportionnels à l'extraction** (même rapport ajouts / extraction qu'en 1999-2009) et
l'ancienne méthode (tendance des réserves).

Erreur moyenne (en valeur absolue, 9 métaux) :

| Horizon | Bilan, ajouts constants (premier modèle) | Bilan, ajouts proportionnels (modèle principal) | Tendance des réserves |
| --- | --- | --- | --- |
| 2014 (5 ans) | 9 % | 8 % | 8 % |
| 2019 (10 ans) | 15 % | 14 % | 13 % |
| 2024 (15 ans) | 24 % | 13 % | 12 % |

En 2024, métal par métal : cuivre −24 % (ajouts constants) contre −1 % (proportionnels) ; argent −24 % contre −1 % ;
zinc −33 % contre −4 % ; or −40 % contre −32 % ; étain −45 % contre −44 % (réserve de 2024 publiée comme un minimum).

Ce qu'on en retient :
- **L'hypothèse du premier modèle (ajouts constants) est pessimiste** : elle sous-estime presque toujours les réserves. Quand
  l'extraction augmente, on cherche plus et des gisements deviennent rentables, donc on ajoute plus. Pour le cuivre,
  les ajouts sont passés d'environ 35 Mt par an (1999-2009) à environ 50 Mt par an (2009-2019).
- **Les ajouts proportionnels à l'extraction collent beaucoup mieux** pour le cuivre, l'argent et le zinc.
- La tendance des réserves prédit bien leur niveau à 15 ans, mais on ne peut pas l'utiliser pour l'épuisement : elle
  compte l'extraction deux fois (section 5.5). Les ajouts proportionnels sont la façon cohérente d'en tenir compte.
- **Conséquence** : les années avant épuisement avec ajouts constants sont plutôt une **estimation basse** pour le
  cuivre, l'argent et le zinc. C'est pourquoi le modèle principal du cuivre et du palladium utilise des découvertes
  proportionnelles à l'extraction, plafonnées par les ressources USGS (section 5.7). Sur les 9 métaux, l'erreur moyenne en
  2024 passe de 24 % (ajouts constants) à 13 % (ajouts proportionnels).

### 5.7 Le modèle principal du cuivre et du palladium, et deux tests de robustesse

Le premier modèle (section 5.5) reposait sur deux hypothèses discutables : des découvertes **constantes** chaque année,
et une extraction hors IA qui **augmente** comme entre 2000 et 2024. En séance 4, on a testé chacune sur nos deux métaux
principaux. Le premier test (découvertes proportionnelles, plafonnées) collant mieux au passé (section 5.6), il est
devenu le **modèle principal** du cuivre et du palladium ; l'ancien modèle (ajouts constants) est devenu un test.
Le code est dans `gpu_minerais.py` (fonctions `bilan_plafonne` et `principal`, sections « 4 ter » et « 4 quater ») ;
la marche à suivre de la séance 4 dans `docs/CONSIGNES_SEANCE_4.md`.

#### Extraction, pas consommation

Le modèle ne parle que d'**extraction** (le métal sorti des mines), pas de **consommation** (le métal utilisé, y compris
le métal recyclé). Pour le cuivre en 2024, l'USGS donne 23 Mt extraits contre 27 Mt de cuivre raffiné : l'écart vient
surtout du recyclage. La question porte sur les réserves, c'est-à-dire le métal **dans le sol**, et seule l'extraction
les fait baisser. Supposer une « consommation hors IA constante » revient donc à supposer une **extraction hors IA
constante**, à part du recyclage inchangée. Nous n'avons d'ailleurs pas de données sur la consommation mondiale.

#### Le modèle principal : découvertes proportionnelles à l'extraction, plafonnées par l'USGS

**Pourquoi.** La validation (section 5.6) montre que des découvertes proportionnelles à l'extraction collent mieux au
passé que des découvertes constantes (cuivre : −1 % d'erreur au lieu de −24 %). Mais sans limite, elles feraient grossir
les réserves à l'infini : dès 2066, les réserves de cuivre dépasseraient tout le cuivre que l'USGS estime exister. On les
plafonne donc par les **ressources mondiales** estimées par l'USGS (rapport 2025, paragraphe « World Resources » ; relevé
détaillé dans `docs/PLAFONDS_USGS_2025.md`) :

| | Rapport découvert / extrait (k), 1999-2025 | Plafond (ressources mondiales) | Source |
| --- | --- | --- | --- |
| Cuivre | 2,375 | 5 Gt : 1,5 Gt identifiées non extraites + 3,5 Gt non découvertes, état 2015 | USGS 2025, p. 69 du PDF |
| Palladium (platinoïdes) | 1,523 | plus de 100 000 t (un minimum), état fin 2024 | USGS 2025, p. 141 du PDF |

**Calcul.** Chaque année :

```
découvertes(t) = k × extraction hors IA(t), sans que réserves + extrait depuis l'année du plafond dépasse le plafond
réserves(t)    = réserves(t−1) + découvertes(t) − extraction hors IA(t) − extraction pour les puces(t)
```

Pour le cuivre, le compteur « extrait depuis 2015 » démarre à l'extraction 2016-2025 ; pour les platinoïdes, à celle de
2025. Les puces ne créent pas de découvertes.

#### Test 1 : ajouts constants (l'ancien modèle)

Les ajouts valent chaque année la moyenne 1999-2025 (cuivre 42,5 Mt, platinoïdes 560 t), quelle que soit l'extraction
(section 5.5). La validation montre que c'est pessimiste pour le cuivre.

#### Test 2 : extraction hors IA constante (proposé par l'enseignant)

**Pourquoi.** Dans le modèle principal, l'extraction hors IA augmente : les réserves s'épuisent **même sans l'IA**, et
l'effet des puces se mélange à celui du reste de l'économie. En bloquant l'extraction hors IA au niveau de 2025 (cuivre
22,99 Mt, platinoïdes 358 t), on raisonne « toutes choses égales par ailleurs ». Les découvertes restent celles du
modèle principal (k × extraction, plafonnées).

#### Résultats

![Trois façons de compter](figures/gpu_8_robustesse.png)

Années avant épuisement, durée de vie des puces 5 ans :

| | Sans GPU | 1. Parc stable | 2. +15 %/an | 3. +24 %/an | 4. +60 %/an | 5. Courbe en S |
| --- | --- | --- | --- | --- | --- | --- |
| **Cuivre**, modèle principal (découvertes proportionnelles, plafonnées) | 75 | 75 | 69 | **52** | 24 | 75 |
| Cuivre, test 1 (ajouts constants) | 68 | 68 | 63 | **47** | 23 | 68 |
| Cuivre, test 2 (extraction hors IA constante) | 209 | 209 | 78 | **52** | 24 | 208 |
| **Palladium**, modèle principal (découvertes proportionnelles, plafonnées) | 158 | 158 | 65 | **45** | 21 | 157 |
| Palladium, test 1 (ajouts constants) | 240 | 240 | 67 | **45** | 21 | 239 |
| Palladium, test 2 (extraction hors IA constante) | 277 | 278 | 66 | **45** | 21 | 273 |

Ce qu'on en retient :
- **Au rythme récent, les trois versions donnent presque la même chose** : 47 à 52 ans pour le cuivre, 45 ans pour le
  palladium. Notre conclusion ne dépend donc ni de l'hypothèse sur les découvertes, ni de celle sur le reste de
  l'économie.
- **Le modèle principal change surtout le cas sans GPU** : le cuivre gagne 7 ans (75 au lieu de 68) ; le palladium en
  perd (158 au lieu de 240), parce que son plafond est un minimum (« plus de 100 millions de kg ») : sans IA, il est
  atteint vers 2063, puis on ne découvre plus rien. 158 ans est donc un minimum.
- **Le test 2 isole l'effet de l'IA.** Si le reste de l'économie extrayait toujours autant qu'en 2025, les réserves
  tiendraient plus de 200 ans sans les puces (cuivre 209 ans, palladium 277 ans) ; avec les puces au rythme récent,
  52 et 45 ans : **c'est alors l'IA qui épuise les réserves.**
- **Durée de vie des puces** (3, 5 ou 9 ans), modèle principal au rythme récent : cuivre 51 à 52 ans, palladium 44 à
  46 ans. **Courbe en S** (τ = 3, 5 ou 8 ans) : cuivre 75 ans, palladium 153 à 158 ans, comme sans GPU.
- **Si la croissance des puces s'arrête** (parc stable, courbe en S), toutes les versions restent au niveau sans GPU.

## 6. Ce qu'on peut en conclure

**Deux métaux résument l'effet des puces d'IA : le palladium, le plus touché en proportion, et le cuivre, le plus
utilisé en quantité.** Au rythme actuel, le problème vient d'abord de la vitesse des mines, qui ne suivraient pas la
demande (vers 2050 pour le palladium, 2067 pour le cuivre), puis du stock, qui serait épuisé en 45 et 52 ans.

1. **Aujourd'hui, les puces pèsent peu.** Une carte A100 contient environ 1,4 kg de cuivre et 0,2 g de palladium
   (Falk et al.). Les puces d'IA vendues en 2024 prennent **0,7 % du palladium** extrait dans le monde et **0,05 % du
   cuivre** (section 5.4), 9 fois plus que les seuls supercalculateurs recensés.
2. **Le renouvellement crée un plancher.** Les puces durent environ 5 ans : même si leur nombre arrête de croître, il
   faut en refabriquer environ 3,7 millions par an (section 5.2).
3. **Si la croissance s'arrête** (parc stable ou courbe en S), les réserves ne bougent presque pas : au moins 158 ans
   pour le palladium (157 avec la courbe en S), 75 ans pour le cuivre, comme sans GPU (section 5.7).
4. **Si la croissance récente continue** (+24 % par an, ventes 2024-2025) :

   | | Palladium | Cuivre |
   | --- | --- | --- |
   | Les puces demandent 10 % de la production mondiale de 2024 | vers 2039 | vers 2052 |
   | Les puces demandent l'équivalent de toute la production de 2024 | vers 2050 | vers 2062 |
   | Les puces demandent autant que tout le reste de l'économie, dont l'extraction continue de croître (section 5.4) | vers 2050 | vers 2067 |
   | Années avant épuisement des réserves (sans GPU → avec GPU) | 158 → **45 ans** | 75 → **52 ans** |

   Au rythme historique des supercalculateurs (+60 % par an), borne haute impossible à tenir longtemps : 21 ans pour le
   palladium, 24 ans pour le cuivre.
5. **Les mines ne suivent pas.** La demande des puces augmente de 24 % par an, alors que l'extraction mondiale augmente
   de **0,7 % par an pour les platinoïdes** (platine + palladium, USGS 1999-2024) et de **2,4 % par an pour le cuivre**
   (Our World in Data 2000-2024, étape F).
6. **La méthode est validée sur le passé** (section 5.6) : elle prédit l'extraction du cuivre à 10 % près sur 20 ans,
   et les réserves de cuivre à 1 % près sur 15 ans avec des découvertes proportionnelles à l'extraction (−24 % avec des
   ajouts constants, d'où le choix du modèle principal). L'écart entre la croissance des puces et celle des mines, lui,
   est mesuré directement.
7. **Le résultat tient avec d'autres hypothèses** (section 5.7). Avec des ajouts constants, ou avec une extraction hors
   IA constante, on trouve au rythme récent 47 à 52 ans pour le cuivre et 45 ans pour le palladium. Et si le reste de
   l'économie extrayait toujours autant qu'aujourd'hui, les réserves tiendraient plus de 200 ans sans l'IA : **les puces
   les épuiseraient alors en une cinquantaine d'années.**

**Les autres métaux** (ajouts constants, faute de plafond de ressources utilisable). L'argent et l'étain sont touchés
aussi au rythme récent (64 → 48 ans et 48 → 38 ans). L'or perd 6 ans
(50 → 44). Pour le plomb, le zinc, le nickel, le cobalt et l'antimoine, les puces ne changent rien au rythme récent :
leurs réserves sont limitées par le reste de l'économie.

**En une phrase :** au rythme actuel, les puces d'IA demanderaient autant de palladium que tout le reste de l'économie
vers 2050, et autant de cuivre vers 2067, et les réserves seraient épuisées en 45 ans au lieu d'au moins 158 (palladium)
et en 52 ans au lieu de 75 (cuivre) : le problème vient d'abord de la vitesse des mines, puis du stock. Ce n'est pas
l'IA d'aujourd'hui qui pose problème, c'est sa croissance.

## 7. Limites

- **Une seule carte mesurée** : l'A100 (2020). On applique sa composition à toutes les puces vendues (H100, B200, TPU de
  Google, puces d'Amazon…), qui sont plus grosses ou différentes.
- **Seule la carte est comptée** : pas le serveur autour (carte mère, alimentation, châssis, réseau).
- **Métaux propres aux puces absents** : le gallium, le germanium et l'indium ne sont pas dans la mesure de Falk et al.
- **Le cuivre de la carte n'est presque pas dans la puce elle-même** : 1,3 kg sur 1,4 kg sont dans un seul des quatre
  ensembles mesurés par Falk et al. (« Aloo 1 »), contre 5 g dans la puce (« Main DI »).
- **Ventes** : estimations d'Epoch AI (intervalle à 90 % d'environ ×2), pour les principaux fabricants seulement
  (NVIDIA, Google, Amazon, AMD, Huawei) ; ce sont des puces livrées, pas forcément installées ; avant 2022, les ventes
  sont reconstituées avec le rythme des supercalculateurs.
- **Scénarios** : les scénarios 3 et 4 viennent des données ; les scénarios 2 et 5 (y compris τ) sont des hypothèses,
  testées sur plusieurs valeurs.
- **Durée de vie** : hypothèse d'Epoch AI (5 ans), testée de 3 à 9 ans.
- **Palladium** : l'USGS ne donne que les réserves de tous les platinoïdes, révisées très rarement. Le bilan est fait
  sur tous les platinoïdes (réserves, ajouts, extraction platine + palladium), et le palladium des puces y est ajouté
  tel quel.
- **Le recyclage n'est pas compté** : les puces remplacées pourraient rendre une partie de leurs métaux.
- **Les ajouts futurs** sont prolongés à partir du passé : k fois l'extraction hors IA pour le cuivre et le palladium
  (k mesuré sur 1999-2025), la moyenne 1999-2025 pour les autres métaux. Ils mélangent vraies découvertes et
  réévaluations (prix, techniques, révisions d'un pays), et ne réagissent pas à la demande des puces.
  Six éditions seulement, tous les cinq ans : les ajouts d'une période sont bruités (cobalt, platinoïdes).
- **Réserves « au moins »** : pour le nickel, l'étain, l'antimoine et les platinoïdes, l'USGS donne un minimum (« > ») ;
  les années sont donc des minimums.
- **L'extraction du reste de l'économie** continue sa tendance 2000-2024 pendant tout le calcul. Le test 2 (section 5.7)
  la suppose constante : c'est une simplification pour isoler l'effet de l'IA, pas une prévision.
- **Extraction et non consommation** : nous n'avons de données ni sur la consommation mondiale ni sur le recyclage ; nous
  supposons que la part du recyclage ne change pas.
- **Plafonds USGS (modèle principal)** : celui du cuivre date de 2015 ; celui des platinoïdes est un minimum (« plus de
  100 millions de kg ») : les 158 ans sans GPU du palladium sont donc un minimum. Pas de plafond utilisable pour l'argent
  et l'étain (aucun chiffre), ni pour le zinc, le plomb et le cobalt (seulement les ressources déjà identifiées) : le
  modèle principal ne porte que sur le cuivre et le palladium.
- Une durée de réserves est **un indicateur de tension, pas une date**.

## 8. Figures

| Fichier | Contenu |
| --- | --- |
| `figures/gpu_1_rythme_puces.png` | Puces des supercalculateurs et puces vendues par an (échelle log), avec la tendance |
| `figures/gpu_2_ventes_projetees.png` | Puces à produire selon les 5 scénarios, renouvellement compris (bande : durée de vie 3 à 9 ans) |
| `figures/gpu_3_part_production.png` | Part de la production mondiale 2024 par métal, et projection du palladium et du cuivre selon les 5 scénarios |
| `figures/gpu_4_epuisement.png` | Années avant épuisement de chaque métal selon les 5 scénarios, sans ajouts et avec ajouts moyens |
| `figures/gpu_5_epuisement_essentiel.png` | L'essentiel : années avant épuisement du palladium, du cuivre, de l'argent et de l'étain, une barre par scénario |
| `figures/gpu_6_bilan_reserves.png` | Évolution des réserves de ces quatre métaux : passé (éditions USGS) et bilan annuel futur selon les 5 scénarios |
| `figures/gpu_7_validation.png` | Validation sur le passé : extraction prédite en 2004 et réserves prédites en 2009, contre la réalité |
| `figures/gpu_8_robustesse.png` | Séance 4 : années avant épuisement du cuivre et du palladium selon les trois versions du modèle |
| `figures/gpu_9_croisement.png` | Les courbes qui se croisent : demande des puces contre extraction minière hors IA, cuivre et palladium, selon les 5 scénarios |

Tableau : `resultats/reserves_ajouts.csv` (évolution des réserves par période : réserves, extraction, ajouts).

## Pour aller plus loin

- **Puces plus lourdes** : ajuster les métaux par puce selon la puissance des puces récentes (test de sensibilité).
- **Recyclage** : retirer des puces la part de métal récupérée en fin de vie, si une source fiable donne ce taux.
