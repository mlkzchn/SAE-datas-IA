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
 Anciennes éditions USGS (découvertes) --->  ANNÉES AVANT QUE L'EXTRACTION CUMULÉE DÉPASSE LES RÉSERVES
```

## 2. Les données utilisées

| Fichier | Source | Ce qu'on en prend |
| --- | --- | --- |
| `donnees/epoch_ventes_puces/ai_chip_sales_timelines_by_chip.csv` | Epoch AI, [Data on AI chip sales](https://epoch.ai/data/ai-chip-sales) (CC BY 4.0) | Nombre de puces d'IA vendues par trimestre et par modèle (NVIDIA depuis 2022, Google depuis 2023, AMD, Amazon, Huawei depuis 2024), avec un intervalle à 90 % |
| `donnees/epoch_gpu_clusters.csv` | Epoch AI, GPU Clusters (CC BY 4.0) | Puces des 482 supercalculateurs d'IA recensés, par année de mise en service (2010-2024) : sert au rythme sur 10 ans |
| `donnees/duree_de_vie/sources_duree_de_vie.csv` | Epoch AI, études de pannes, rapports annuels | Durée de vie des puces : 5 ans retenus, 3 et 9 ans testés |
| `donnees/composition/composition_a100_total.csv` | Falk et al. 2025, *More than Carbon*, [arXiv 2509.00093](https://arxiv.org/abs/2509.00093), [dépôt](https://github.com/sophia-falk/more-than-carbon) (CC BY-SA 4.0) | Grammes de 34 éléments dans une carte NVIDIA A100, mesurés en laboratoire |
| `donnees/usgs_mcs2026_commodities.csv` | USGS, Mineral Commodity Summaries 2026 (domaine public) | Production minière mondiale 2024 et 2025, réserves mondiales 2025 |
| `donnees/owid_minerals.parquet` | Our World in Data, d'après USGS et BGS (CC BY 4.0) | Production minière mondiale par année (croissance de l'extraction 2000-2024) |
| `donnees/usgs_reserves_historique.csv` | Six éditions des rapports USGS (`donnees/usgs_mcs_anciens/`, 2000 à 2025) | Réserves annoncées à chaque édition (croissance des réserves, donc découvertes) |

On garde les 10 métaux de l'A100 qui ont à la fois une production et des réserves : cuivre, étain, nickel, zinc, plomb,
argent, palladium, antimoine, or, cobalt.

**Pourquoi deux bases Epoch AI ?** Les ventes comptent **toutes** les puces (7,7 millions en 2024), alors que les
supercalculateurs recensés n'en contiennent que 846 000 (9 fois moins). Mais les ventes ne commencent qu'en 2022 et
ajoutent des marques en route (AMD, Amazon, Huawei en 2024) : leur croissance est gonflée. On prend donc **le niveau dans
les ventes** et **le rythme dans les supercalculateurs** (10 ans de recul).

## 3. Les modèles

| Modèle | Sur quelle base | Pour obtenir quoi |
| --- | --- | --- |
| **Régression log-linéaire** : droite ajustée sur le logarithme d'une quantité en fonction de l'année ; la pente b donne la croissance annuelle `exp(b) − 1` | Supercalculateurs (puces), Our World in Data (extraction), anciennes éditions USGS (réserves) | Rythme des puces, croissance de l'extraction, croissance des réserves |
| **Robustesse** : la même régression sur plusieurs périodes, et un contrôle sur les ventes | Supercalculateurs, ventes | Vérifier que le rythme ne dépend pas de la période |
| **Modèle stock-flux** (parc de puces avec durée de vie) | Ventes, rythme, durée de vie | Le nombre de puces à produire chaque année, remplacements compris |
| **Cinq scénarios de croissance du parc**, dont une **courbe en S** (croissance qui diminue chaque année) | Ventes, supercalculateurs | Une fourchette de résultats plutôt qu'un seul chiffre extrapolé |
| **Calcul direct** (multiplication, division) | Falk × puces, puis USGS | Tonnes de métal, part de la production mondiale |
| **Modèle de projection** (simulation année par année) | Tout ensemble | Années avant que l'extraction cumulée dépasse les réserves, selon le rythme et la durée de vie |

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
3. **Nettoyer** : enlever les virgules et le signe « > » (noter que la valeur est un minimum) ; convertir en tonnes
   (`thousand metric tons` × 1 000, `kilograms` / 1 000).
4. **Calcul direct** : part des GPU = tonnes (étape D) / production 2024. Attendu : palladium 0,72 %, cuivre 0,046 %.

### Étape F : Our World in Data (`owid_minerals.parquet`) et anciennes éditions USGS (`usgs_reserves_historique.csv`)

1. **Extraction** : garder `country == "World"`, colonne `production_<métal>_mine_tonnes` (palladium :
   `production_platinum_group_metals_mine__palladium_tonnes`, seulement 2020-2024) ; **régression log-linéaire** sur
   2000-2024. Attendu pour le cuivre : +2,4 %/an.
2. **Réserves** : pour chaque métal de `usgs_reserves_historique.csv` (`annee_donnees`, `minerai`, `reserves`),
   **régression log-linéaire** des réserves annoncées sur le temps. Attendu pour le cuivre : +4,3 %/an. Une croissance
   positive veut dire que les découvertes ont ajouté plus qu'on n'a extrait.

### Étape G : le modèle de projection (tout ensemble)

Pour chaque métal, chaque scénario et chaque durée de vie L :

```python
def annees_epuisement(P0, R0, g_ext, gpu, h_res=0.0):
    # P0 = production 2025 (E), R0 = réserves 2025 (E), g_ext = croissance de l'extraction (F),
    # gpu(t) = tonnes de métal des puces à produire l'année t (C x D), h_res = croissance des réserves (F, ou 0)
    reste = P0 - gpu(2025)
    cumul = 0.0
    for n in range(1, 301):
        cumul += reste * (1 + g_ext) ** n + gpu(2025 + n)
        if cumul >= R0 * (1 + h_res) ** n:
            return n          # années avant épuisement (n = 1 pour 2026)
    return None               # plus de 300 ans
```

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

### 5.5 Dans combien d'années les réserves seraient-elles épuisées ?

#### Ce que mesure ce chiffre

Pour chaque métal, on additionne année après année tout ce qui est extrait dans le monde (le reste de l'économie
**plus** les puces d'IA), et on cherche **l'année où ce total dépasse les réserves**. Le résultat est un nombre
d'années à partir de 2025.

Ce n'est **pas une date de pénurie** : c'est un indicateur de tension. Il dit « à ce rythme, les réserves connues ne
suffiraient plus vers telle année ». Dans la réalité, on trouve de nouveaux gisements, on recycle, les prix montent et
la demande s'adapte.

#### Deux façons de compter les réserves

- **Réserves connues aujourd'hui** (réserves figées) : on suppose qu'on ne découvre plus rien. C'est la vision la plus
  pessimiste.
- **Avec découvertes** : les réserves continuent d'augmenter au même rythme qu'entre 2000 et 2025 (mesuré dans les
  anciennes éditions de l'USGS). C'est la vision la plus réaliste pour les métaux dont les réserves ont beaucoup
  augmenté (cuivre, argent, nickel).

Pour le **palladium**, on n'a pas l'évolution des réserves : on utilise donc les réserves connues.

#### L'essentiel : les quatre métaux sur lesquels les GPU ont un effet

![Années avant épuisement des quatre métaux sensibles](figures/gpu_5_epuisement_essentiel.png)

| Scénario de croissance des puces | Palladium | Cuivre | Argent | Nickel |
| --- | --- | --- | --- | --- |
| **Sans GPU** (référence) | plus de 300 ans | plus de 300 ans | plus de 300 ans | 83 ans (vers 2108) |
| 1. Parc stable (on ne fait que remplacer) | plus de 300 ans | plus de 300 ans | plus de 300 ans | 83 ans |
| 5. Courbe en S (la croissance ralentit puis s'arrête) | plus de 300 ans | plus de 300 ans | plus de 300 ans | 83 ans |
| 2. Ralentissement fort (+15 %/an) | 65 ans (vers 2090) | 99 ans (vers 2124) | 98 ans (vers 2123) | 81 ans |
| 3. **Rythme récent mesuré (+24 %/an)** | **44 ans (vers 2069)** | **57 ans (vers 2082)** | **56 ans (vers 2081)** | **62 ans (vers 2087)** |
| 4. Rythme historique mesuré (+60 %/an) | 21 ans (vers 2046) | 24 ans (vers 2049) | 24 ans (vers 2049) | 29 ans (vers 2054) |

Palladium : réserves connues ; cuivre, argent, nickel : avec découvertes. Durée de vie des puces : 5 ans.

**Comment le lire** :
- **Si les puces d'IA arrêtent de se multiplier** (parc stable ou courbe en S), elles ne raccourcissent pas les réserves :
  on reste au même niveau que sans GPU.
- **Si elles continuent au rythme récent** (+24 % par an, mesuré entre 2024 et 2025), le palladium passe de plus de
  300 ans à **44 ans**, et le cuivre et l'argent de plus de 300 ans à **environ 57 ans**.
- **Au rythme historique** (+60 % par an), tout tombe à **20 à 30 ans**. C'est une borne haute : ce rythme ferait
  demander aux puces toute la production mondiale de palladium vers 2036, ce qui est impossible.
- **Conclusion** : les GPU ne menacent ces métaux que si leur croissance continue longtemps. Tout dépend donc de
  jusqu'où ira la croissance des puces.

#### Les métaux sur lesquels les GPU ne changent presque rien

| Métal | Sans GPU | Avec GPU au rythme récent (+24 %/an) | Avec GPU au rythme historique (+60 %/an) |
| --- | --- | --- | --- |
| Étain | 20 ans (réserves connues), 15 ans (avec découvertes) | 20 / 15 ans | 17 / 14 ans |
| Zinc | 17 / 19 ans | 17 / 19 ans | 17 / 19 ans |
| Or | 18 / 22 ans | 18 / 22 ans | 17 / 20 ans |
| Plomb | 18 / 26 ans | 18 / 26 ans | 18 / 26 ans |
| Cobalt | 19 / 27 ans | 19 / 27 ans | 19 / 27 ans |
| Antimoine | 21 ans (réserves connues) | 21 ans | 21 ans |

Ces métaux ont **déjà des réserves courtes sans les GPU** (15 à 27 ans), à cause du reste de l'économie (batteries,
construction, électronique…). Les puces d'IA n'en prennent qu'une part infime : elles ne changent pas le résultat.
Pour l'étain, les réserves annoncées ont baissé depuis 2000, d'où moins d'années « avec découvertes ».

#### Le détail complet

Données utilisées pour chaque métal :

| Métal | Réserves (t) | Années au rythme constant | Croissance de l'extraction | Croissance des réserves |
| --- | --- | --- | --- | --- |
| Palladium | au moins 76 000 (tous platinoïdes) | 400 | −2,9 %/an (2020-2024 seulement) | pas de donnée |
| Étain | au moins 6 000 000 | 21 | +0,8 %/an | −2,2 %/an |
| Cuivre | 980 000 000 | 43 | +2,4 %/an | +4,3 %/an |
| Argent | 610 000 | 23 | +1,6 %/an | +3,9 %/an |
| Or | 66 000 | 20 | +1,5 %/an | +1,2 %/an |
| Nickel | au moins 140 000 000 | 36 | +4,3 %/an | +3,7 %/an |
| Antimoine | au moins 2 000 000 | 18 | −1,2 %/an | pas de donnée |
| Plomb | 95 000 000 | 21 | +1,8 %/an | +1,7 %/an |
| Zinc | 240 000 000 | 18 | +1,6 %/an | +0,9 %/an |
| Cobalt | 12 000 000 | 39 | +7,0 %/an | +2,6 %/an |

« Années au rythme constant » = réserves / production de 2025 : le calcul le plus simple, sans croissance.

**Réserves connues aujourd'hui** (années avant épuisement, durée de vie des puces 5 ans) :

| Métal | Sans GPU | 1. Parc stable | 2. +15 %/an | 3. +24 %/an | 4. +60 %/an | 5. Courbe en S |
| --- | --- | --- | --- | --- | --- | --- |
| **Palladium** | plus de 300 | plus de 300 | 65 | **44** | **21** | plus de 300 |
| **Cuivre** | 30 | 30 | 30 | 29 | **21** | 30 |
| Étain | 20 | 20 | 20 | 20 | 17 | 20 |
| Argent | 20 | 20 | 20 | 20 | 19 | 20 |
| Or | 18 | 18 | 18 | 18 | 17 | 18 |
| Nickel | 22 | 22 | 22 | 22 | 22 | 22 |
| Antimoine | 21 | 21 | 21 | 21 | 21 | 21 |
| Cobalt | 19 | 19 | 19 | 19 | 19 | 19 |
| Plomb | 18 | 18 | 18 | 18 | 18 | 18 |
| Zinc | 17 | 17 | 17 | 17 | 17 | 17 |

**Avec découvertes** (durée de vie des puces 5 ans) :

| Métal | Sans GPU | 1. Parc stable | 2. +15 %/an | 3. +24 %/an | 4. +60 %/an | 5. Courbe en S |
| --- | --- | --- | --- | --- | --- | --- |
| **Cuivre** | plus de 300 | plus de 300 | 99 | **57** | **24** | plus de 300 |
| **Argent** | plus de 300 | plus de 300 | 98 | **56** | **24** | plus de 300 |
| **Nickel** | 83 | 83 | 81 | **62** | **29** | 83 |
| Cobalt | 27 | 27 | 27 | 27 | 27 | 27 |
| Plomb | 26 | 26 | 26 | 26 | 26 | 26 |
| Or | 22 | 22 | 22 | 22 | 20 | 22 |
| Zinc | 19 | 19 | 19 | 19 | 19 | 19 |
| Étain | 15 | 15 | 15 | 15 | 14 | 15 |
| Palladium, antimoine | pas de donnée sur l'évolution des réserves | | | | | |

Pourquoi le cuivre a 30 ans en réserves figées mais plus de 300 ans avec découvertes : ses réserves annoncées ont
presque triplé depuis 2000 (+4,3 %/an), plus vite que l'extraction (+2,4 %/an). Si cela continue, on ne les épuise
jamais, sauf si les puces font exploser la demande.

#### Est-ce que ces résultats sont solides ?

- **Durée de vie des puces** (3, 5 ou 9 ans) : presque aucun effet. À +24 %/an, un an d'écart (cuivre 56 à 58 ans,
  palladium 43 à 45 ans) ; à +60 %/an, résultats identiques.
- **Vitesse de la courbe en S** (τ = 3, 5 ou 8 ans) : dans tous les cas, aucun métal ne s'épuise plus vite que sans
  GPU.
- **Ce qui change vraiment le résultat, c'est le rythme de croissance des puces** : c'est pour ça qu'on donne une
  fourchette de cinq scénarios plutôt qu'un seul chiffre.

## 6. Ce qu'on peut en conclure

- **En comptant toutes les puces vendues**, les GPU demandent déjà **0,7 % du palladium** extrait dans le monde (2024),
  et environ 0,05 % du cuivre et de l'étain : 9 fois plus que les seuls supercalculateurs recensés.
- **Le renouvellement crée un plancher** : même si le parc arrête de grandir, il faut produire environ 3,7 millions de
  puces par an pour remplacer les puces usées (0,34 % du palladium mondial).
- **Tout dépend du rythme**, d'où la fourchette des cinq scénarios :
  - **si la croissance ralentit et sature** (courbe en S), les GPU prennent durablement quelques pour cent du
    palladium (environ 3,6 %) mais **ne raccourcissent pas les réserves** ;
  - **au rythme récent** (+24 %/an), le palladium tomberait de plus de 300 ans à **44 ans**, le cuivre et l'argent
    (avec découvertes) de plus de 300 ans à **environ 57 ans**, le nickel de 83 à **62 ans** ;
  - **au rythme historique** (+60 %/an), à **environ 20 à 30 ans** pour ces quatre métaux. Ce scénario est une borne
    haute : il demanderait toute la production mondiale de palladium vers 2036.
- **Les métaux les plus sensibles aux GPU** sont le **palladium**, le **cuivre**, l'**argent** et le **nickel**. Pour
  les autres (zinc, plomb, or, étain, cobalt), les GPU ne changent presque rien : leurs réserves sont déjà tendues
  pour d'autres raisons (15 à 27 ans).
- **La vraie question n'est donc pas la quantité d'aujourd'hui, mais jusqu'où la croissance des puces va aller.**

## 7. Limites

- **Une seule carte mesurée** : l'A100 (2020). On applique sa composition à toutes les puces vendues (H100, B200, TPU de
  Google, puces d'Amazon…), qui sont plus grosses ou différentes.
- **Seule la carte est comptée** : pas le serveur autour (carte mère, alimentation, châssis, réseau).
- **Métaux propres aux puces absents** : le gallium, le germanium et l'indium ne sont pas dans la mesure de Falk et al.
- **Le cuivre de la carte est surtout dans le radiateur**, pas dans la puce elle-même.
- **Ventes** : estimations d'Epoch AI (intervalle à 90 % d'environ ×2), pour les principaux fabricants seulement
  (NVIDIA, Google, Amazon, AMD, Huawei) ; ce sont des puces livrées, pas forcément installées ; avant 2022, les ventes
  sont reconstituées avec le rythme des supercalculateurs.
- **Scénarios** : les scénarios 3 et 4 viennent des données ; les scénarios 2 et 5 (y compris τ) sont des hypothèses,
  testées sur plusieurs valeurs.
- **Durée de vie** : hypothèse d'Epoch AI (5 ans), testée de 3 à 9 ans.
- **Palladium** : réserves de tous les platinoïdes (borne haute, donc résultat optimiste) ; production connue seulement
  sur 2020-2024.
- **Le recyclage n'est pas compté** : les puces remplacées pourraient rendre une partie de leurs métaux.
- **Les découvertes futures** sont prolongées à partir du passé (2000-2025) : une durée de réserves est un indicateur
  de tension, pas une date. Pour l'étain, les réserves annoncées ont baissé depuis 2000.

## 8. Figures

| Fichier | Contenu |
| --- | --- |
| `figures/gpu_1_rythme_puces.png` | Puces des supercalculateurs et puces vendues par an (échelle log), avec la tendance |
| `figures/gpu_2_ventes_projetees.png` | Puces à produire selon les 5 scénarios, renouvellement compris (bande : durée de vie 3 à 9 ans) |
| `figures/gpu_3_part_production.png` | Part de la production mondiale 2024 par métal, et projection du palladium et du cuivre selon les 5 scénarios |
| `figures/gpu_4_epuisement.png` | Années avant épuisement de chaque métal selon les 5 scénarios, sans et avec découvertes |
| `figures/gpu_5_epuisement_essentiel.png` | L'essentiel : années avant épuisement du palladium, du cuivre, de l'argent et du nickel, une barre par scénario |

## Pour aller plus loin (séance 4)

- **Valider le modèle sur le passé** : apprendre la croissance de l'extraction sur 1980-2004, prédire 2005-2024 et
  comparer à la réalité (Our World in Data).
- **Puces plus lourdes** : ajuster les métaux par puce selon la puissance des puces récentes (test de sensibilité).
