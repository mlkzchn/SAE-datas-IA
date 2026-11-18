# Analyse : les minerais des GPU

Question : **au rythme actuel de l'IA, les métaux contenus dans les GPU risquent-ils de s'épuiser, et dans combien de
temps ?** On ne regarde que le matériel (les cartes graphiques), pas les bâtiments.

Tout se refait avec une commande, depuis la racine du dépôt :

```
python code/gpu_minerais.py
```

Le script lit uniquement `donnees/`, écrit les figures dans `figures/` (fichiers `gpu_*.png`) et tous les chiffres dans
`resultats/gpu_minerais.json`. Bibliothèques : pandas, numpy, matplotlib, pyarrow.

**Tout repose sur des jeux de données** : il n'y a aucune hypothèse tirée d'un rapport.

## 1. La chaîne de calcul

```
 Epoch AI : puces mises en service chaque année          Falk et al. : grammes de chaque métal dans une A100
        |                                                          |
        |---> rythme des puces (+60 %/an)                          |
        v                                                          v
        +--------------> TONNES DE MÉTAL DANS LES PUCES DE 2024 = grammes x nombre de puces <---+
                                         |
                                         v
     Production mondiale (USGS 2026, Our World in Data)  --->  PART DE LA PRODUCTION MONDIALE
                                         |                     et année où elle atteindrait 1 %, 10 %, 100 %
                                         v
     Réserves (USGS 2026) + évolution des réserves (éditions USGS 2000-2025)
     + croissance de l'extraction (Our World in Data 2000-2024)
                                         |
                                         v
     ANNÉES AVANT QUE L'EXTRACTION CUMULÉE DÉPASSE LES RÉSERVES, selon le rythme des GPU
```

## 2. Les données utilisées

| Fichier | Source | Ce qu'on en prend |
| --- | --- | --- |
| `donnees/epoch_gpu_clusters.csv` | Epoch AI, GPU Clusters (CC BY 4.0) | `First Operational Date` et `Chip quantity (primary)` de 482 supercalculateurs d'IA : nombre de puces mises en service chaque année |
| `donnees/composition/composition_a100_total.csv` | Falk et al. 2025, *More than Carbon*, [arXiv 2509.00093](https://arxiv.org/abs/2509.00093), [dépôt](https://github.com/sophia-falk/more-than-carbon) (CC BY-SA 4.0) | Grammes de 34 éléments dans une carte NVIDIA A100, mesurés en laboratoire. Extraits du classeur Excel des auteurs par `donnees/composition/extraire_composition_a100.py` |
| `donnees/usgs_mcs2026_commodities.csv` | USGS, Mineral Commodity Summaries 2026 (domaine public) | Production minière mondiale 2024 et 2025, réserves mondiales 2025 |
| `donnees/owid_minerals.parquet` | Our World in Data, d'après USGS et BGS (CC BY 4.0) | Production minière mondiale par année, pour mesurer la croissance de l'extraction (2000-2024) |
| `donnees/usgs_reserves_historique.csv` | Six éditions des rapports USGS (`donnees/usgs_mcs_anciens/`, 2000 à 2025) | Réserves annoncées à chaque édition, pour mesurer la croissance des réserves (découvertes) |

On garde les 10 métaux de l'A100 pour lesquels on a à la fois la production et les réserves : cuivre, étain, nickel,
zinc, plomb, argent, palladium, antimoine, or, cobalt.

## 3. Ce qu'il faut faire sur chaque base

Les modèles utilisés sont simples :

| Modèle | Sur quelle base | Pour obtenir quoi |
| --- | --- | --- |
| **Régression log-linéaire** (croissance exponentielle) : on ajuste une droite sur le logarithme d'une quantité en fonction de l'année ; la pente b donne la croissance annuelle `exp(b) − 1` | Epoch AI (puces), Our World in Data (extraction), USGS anciennes éditions (réserves) | Le rythme des puces, la croissance de l'extraction, la croissance des réserves |
| **Robustesse** : la même régression sur plusieurs périodes | Epoch AI | Vérifier que +60 %/an ne dépend pas de la période choisie |
| **Calcul direct** (multiplication, division) | Falk × Epoch AI, puis USGS | Les tonnes de métal dans les puces, leur part de la production mondiale |
| **Modèle de projection** (simulation année par année) | Tout ensemble | Les années avant que l'extraction cumulée dépasse les réserves, selon 4 scénarios |

Dans tous les extraits ci-dessous : `import numpy as np, pandas as pd`, et les fichiers sont dans `donnees/`.

### Étape A : Epoch AI (`epoch_gpu_clusters.csv`), le rythme des puces

1. **Charger** et garder deux colonnes : `First Operational Date` (date de mise en service) et `Chip quantity (primary)`
   (nombre de puces).
2. **Nettoyer** : convertir la date en date (`pd.to_datetime(..., errors="coerce")`) ; convertir le nombre de puces en
   nombre (certaines valeurs ont des virgules) ; enlever les lignes sans date ou sans puces.
3. **Agréger** : somme des puces par année de mise en service.
4. **Modèle : régression log-linéaire** sur 2014-2024 :
   ```python
   g = pd.read_csv("donnees/epoch_gpu_clusters.csv", low_memory=False)
   g["annee"] = pd.to_datetime(g["First Operational Date"], errors="coerce").dt.year
   g["puces"] = pd.to_numeric(g["Chip quantity (primary)"].astype(str).str.replace(",", ""), errors="coerce")
   an = g.dropna(subset=["annee", "puces"]).groupby("annee").puces.sum()
   x = an.loc[2014:2024]
   b, a = np.polyfit(x.index, np.log(x.values), 1)     # droite sur le log
   croissance = np.exp(b) - 1                          # attendu : environ 0,60 (+60 %/an)
   r2 = np.corrcoef(x.index, np.log(x.values))[0, 1] ** 2   # attendu : environ 0,88
   ```
5. **Robustesse** : refaire la régression sur 2012-2024, 2016-2024, 2018-2024 et 2020-2024 (attendu : entre 48 et 60 %).
6. **Garder** le nombre de puces de 2024 : **846 372**.
7. **Graphique** : barres des puces par année, en échelle log, avec la droite de tendance.

### Étape B : Falk et al. (`composition/composition_a100_total.csv`), les métaux d'une carte

1. **Charger** : deux colonnes, `element` (symbole chimique) et `grammes_par_carte`.
2. **Garder** les 10 métaux qui ont aussi une production et des réserves : Cu, Sn, Ni, Zn, Pb, Ag, Pd, Sb, Au, Co.
3. **Calcul direct** : tonnes dans les puces de 2024 = `grammes_par_carte × 846 372 / 1 000 000`.
   Attendu : cuivre environ 1 166 t, étain 17 t, palladium 0,17 t.
4. **Graphique** : barres horizontales des grammes par carte, en échelle log.

### Étape C : USGS 2026 (`usgs_mcs2026_commodities.csv`), production et réserves actuelles

1. **Charger** avec `encoding="latin-1"` et garder les lignes dont `Country` contient « World ».
2. **Pour chaque métal** (`Commodity` : Copper, Tin, Nickel, Zinc, Lead, Silver, Palladium, Antimony, Gold, Cobalt) :
   - production 2024 et 2025 : `Statistics == "Production"`, `Statistics_detail == "Mine production: rounded"`
     (palladium : `"Mine production: Palladium, rounded"`) ;
   - réserves 2025 : `Statistics == "Reserves"`, `Statistics_detail == "Reserves: rounded"` (palladium : ligne
     `Platinum-Group Metals`, `"PGM reserves: rounded"`).
3. **Nettoyer** : enlever les virgules et le signe « > » (noter que la valeur est un minimum) ; **convertir l'unité** en
   tonnes (`thousand metric tons` × 1 000, `kilograms` / 1 000).
4. **Calcul direct** :
   - part des GPU = tonnes de l'étape B / production 2024 (attendu : palladium 0,078 %, cuivre 0,005 %) ;
   - années au rythme constant = réserves / production 2025 (attendu : cuivre 43 ans) ;
   - année où la part atteindrait p (1 %, 10 %, 100 %) = `2024 + ln(p / part) / ln(1 + croissance des puces)`.

### Étape D : Our World in Data (`owid_minerals.parquet`), la croissance de l'extraction

1. **Charger** (`pd.read_parquet`) et garder `country == "World"`.
2. **Colonne par métal** : `production_<métal>_mine_tonnes` (par exemple `production_copper_mine_tonnes`) ; pour le
   palladium, `production_platinum_group_metals_mine__palladium_tonnes` (seulement 2020-2024).
3. **Modèle : régression log-linéaire** de la production sur 2000-2024 :
   ```python
   o = pd.read_parquet("donnees/owid_minerals.parquet")
   p = o[o.country == "World"].set_index("year")["production_copper_mine_tonnes"].dropna().loc[2000:2024]
   b, a = np.polyfit(p.index.astype(int), np.log(p.values), 1)
   croissance_extraction = np.exp(b) - 1               # attendu pour le cuivre : environ 0,024 (+2,4 %/an)
   ```

### Étape E : anciennes éditions USGS (`usgs_reserves_historique.csv`), l'évolution des réserves

1. **Charger** : colonnes `annee_donnees`, `minerai`, `reserves` (six éditions, 2000 à 2025, relevées dans les PDF de
   `usgs_mcs_anciens/`).
2. **Pour chaque métal disponible** (cuivre, zinc, plomb, nickel, cobalt, étain, argent, or) :
3. **Modèle : régression log-linéaire** des réserves annoncées sur le temps :
   ```python
   h = pd.read_csv("donnees/usgs_reserves_historique.csv")
   c = h[h.minerai == "Cuivre"].sort_values("annee_donnees")
   b, a = np.polyfit(c.annee_donnees - c.annee_donnees.iloc[0], np.log(c.reserves), 1)
   croissance_reserves = np.exp(b) - 1                 # attendu pour le cuivre : environ 0,043 (+4,3 %/an)
   ```
4. **Interprétation** : une croissance positive veut dire que les découvertes ont ajouté plus de réserves qu'on n'en a
   extrait.

### Étape F : le modèle de projection (tout ensemble)

Pour chaque métal et chaque rythme des GPU r (0, 15 %, 30 %, 60 %) :

```python
def annees_epuisement(P0, R0, gpu0, g_ext, r_gpu, h_res=0.0):
    # P0 = production 2025 (C), R0 = réserves 2025 (C), gpu0 = tonnes des GPU 2024 (B),
    # g_ext = croissance de l'extraction (D), h_res = croissance des réserves (E, ou 0 si réserves figées)
    cumul = 0.0
    for n in range(1, 301):
        cumul += (P0 - gpu0) * (1 + g_ext) ** n + gpu0 * (1 + r_gpu) ** n
        if cumul >= R0 * (1 + h_res) ** n:
            return n          # nombre d'années avant épuisement
    return None               # plus de 300 ans
```

Attendus : palladium (réserves figées) plus de 300 ans sans GPU et 26 ans à +60 % ; cuivre avec découvertes plus de
300 ans sans GPU et 29 ans à +60 %.

**Graphique** : pour chaque métal, des barres par scénario, avec réserves figées à gauche et découvertes à droite.

### Pour aller plus loin (séance 4)

- **Valider le modèle sur le passé** : apprendre la croissance de l'extraction sur 1980-2004, prédire l'extraction
  2005-2024, et comparer à la réalité (Our World in Data) avec l'erreur en pourcentage.
- **Scénario de ralentissement** : au lieu d'une croissance constante, une croissance qui baisse chaque année (courbe en
  S).

## 4. Étape par étape : les résultats

### 4.1 Le rythme des puces (Epoch AI)

- On additionne les puces des supercalculateurs mis en service chaque année.
- On fait une régression linéaire du **logarithme** du nombre de puces sur l'année : la pente donne un taux de
  croissance annuel constant.
- Résultat : **+60 % de puces par an** (2014-2024, R² = 0,88). En 2024 : **846 372 puces** mises en service.
- **Robustesse** : le taux reste entre 48 et 60 % selon la période.

| Période | Croissance des puces | R² |
| --- | --- | --- |
| 2012-2024 | +48 % | 0,78 |
| 2014-2024 | +60 % | 0,88 |
| 2016-2024 | +56 % | 0,85 |
| 2018-2024 | +60 % | 0,95 |
| 2020-2024 | +58 % | 0,91 |

Contrôle : le nombre **cumulé** de puces augmente de +43 % par an (2016-2024).

### 4.2 Les métaux des puces et la part de la production mondiale

Relations :
- **tonnes d'un métal dans les puces de 2024 = grammes par carte × 846 372 / 1 000 000** ;
- **part = ces tonnes / production minière mondiale de 2024** ;
- si les puces continuent d'augmenter de 60 % par an, la part est multipliée par 1,6 chaque année, donc
  **année où la part atteint p = 2024 + ln(p / part 2024) / ln(1,6)**.

| Métal | g par carte | Tonnes (puces 2024) | Part de la production 2024 | 1 % vers | 10 % vers | 100 % vers |
| --- | --- | --- | --- | --- | --- | --- |
| **Palladium** | 0,20 | 0,17 | **0,078 %** | **2029** | **2034** | **2039** |
| Étain | 20,3 | 17,2 | 0,006 % | 2035 | 2040 | 2045 |
| Cuivre | 1 377 | 1 166 | 0,005 % | 2035 | 2040 | 2045 |
| Argent | 0,55 | 0,47 | 0,002 % | 2037 | 2042 | 2047 |
| Or | 0,043 | 0,04 | 0,001 % | 2039 | 2044 | 2048 |
| Nickel | 11,1 | 9,4 | 0,0003 % | 2042 | 2047 | 2052 |
| Antimoine | 0,085 | 0,07 | < 0,0001 % | 2045 | 2050 | 2055 |
| Plomb | 0,66 | 0,56 | < 0,0001 % | 2048 | 2053 | 2058 |
| Zinc | 1,18 | 1,0 | < 0,0001 % | 2049 | 2054 | 2059 |
| Cobalt | 0,016 | 0,01 | < 0,0001 % | 2050 | 2055 | 2060 |

Lecture : aujourd'hui, les GPU demandent très peu de chaque métal. Mais à +60 % par an, la part est multipliée par 10
tous les 5 ans environ. Le **palladium** est le premier concerné, parce qu'on en produit très peu dans le monde
(environ 200 t par an) : la part des GPU y est déjà 15 fois plus forte que pour le cuivre.

### 4.3 Le modèle d'épuisement, métal par métal

Données pour chaque métal : production 2025 et réserves (USGS 2026), croissance de l'extraction 2000-2024
(Our World in Data), croissance des réserves annoncées 2000-2025 (éditions USGS).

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

Relation, pour chaque année n après 2025 :

```
extraction(n) = (production 2025 − métal des GPU 2024) × (1 + croissance de l'extraction)^n   (reste du monde)
              +  métal des GPU 2024 × (1 + r)^n                                              (GPU, r = leur croissance)
réserves(n)   = réserves 2025 × (1 + croissance des réserves)^n                               (0 si réserves figées)
```

On cherche la première année où **l'extraction cumulée dépasse les réserves**, pour quatre rythmes des GPU : aucun,
+15 %, +30 % et +60 % par an (le rythme mesuré).

**Réserves connues aujourd'hui** (années) :

| Métal | Sans GPU | GPU +15 %/an | GPU +30 %/an | GPU +60 %/an |
| --- | --- | --- | --- | --- |
| **Palladium** | plus de 300 | 78 | 44 | **26** |
| Cuivre | 30 | 30 | 29 | 24 |
| Nickel | 22 | 22 | 22 | 22 |
| Antimoine | 21 | 21 | 21 | 21 |
| Étain | 20 | 20 | 20 | 19 |
| Argent | 20 | 20 | 20 | 20 |
| Cobalt | 19 | 19 | 19 | 19 |
| Plomb | 18 | 18 | 18 | 18 |
| Or | 18 | 18 | 18 | 18 |
| Zinc | 17 | 17 | 17 | 17 |

**Avec découvertes** (les réserves continuent d'évoluer comme entre 2000 et 2025) :

| Métal | Sans GPU | GPU +15 %/an | GPU +30 %/an | GPU +60 %/an |
| --- | --- | --- | --- | --- |
| **Cuivre** | plus de 300 | 118 | 54 | **29** |
| **Argent** | plus de 300 | 117 | 54 | **29** |
| **Nickel** | 83 | 83 | 59 | **34** |
| Cobalt | 27 | 27 | 27 | 27 |
| Plomb | 26 | 26 | 26 | 26 |
| Or | 22 | 22 | 22 | 22 |
| Zinc | 19 | 19 | 19 | 19 |
| Étain | 15 | 15 | 15 | 15 |
| Palladium, antimoine | pas de donnée sur l'évolution des réserves | | | |

## 5. Ce qu'on peut en conclure

- **Aujourd'hui, les GPU pèsent peu** : de 0,08 % (palladium) à moins de 0,0001 % de la production mondiale.
- **Le problème, c'est le rythme** : +60 % de puces par an multiplie la demande par 10 tous les 5 ans environ.
- **Les métaux les plus touchés par les GPU** :
  - le **palladium** : plus de 300 ans de réserves sans les GPU, environ **26 ans** au rythme actuel ;
  - le **cuivre** et l'**argent** : plus de 300 ans avec les découvertes sans les GPU, environ **29 ans** au rythme
    actuel ;
  - le **nickel** : 83 ans sans les GPU, environ **34 ans** au rythme actuel.
- **Pour les autres métaux** (zinc, plomb, or, étain, cobalt), les GPU ne changent rien : leurs réserves sont déjà
  tendues pour d'autres raisons (17 à 27 ans), et les GPU n'y prennent qu'une part infime.
- **Si le rythme ralentit**, l'effet diminue vite : à +15 % par an, le cuivre et l'argent tiennent encore plus de
  100 ans.
- **Le rythme de +60 % par an ne peut pas durer** : il ferait demander aux GPU, vers 2045, l'équivalent de toute la
  production mondiale de cuivre de 2024. La vraie question est donc jusqu'où cette croissance peut aller.

## 6. Limites

- **Une seule carte mesurée** : l'A100 (2020). Les cartes récentes (H100, B200) sont plus grosses et plus puissantes ;
  leur composition n'est pas mesurée.
- **Seule la carte est comptée** : pas le serveur autour (carte mère, alimentation, châssis, réseau).
- **Métaux propres aux puces absents** : le gallium, le germanium et l'indium ne sont pas dans la mesure de Falk et
  al., et le tantale y vaut 0.
- **Le cuivre de la carte est surtout dans le radiateur**, pas dans la puce elle-même.
- **Palladium** : l'USGS ne donne pas ses réserves seules, mais celles de tous les platinoïdes (platine, rhodium…) :
  c'est une borne haute, donc un résultat optimiste. Sa production n'est disponible que sur 2020-2024.
- **Epoch AI ne recense que les supercalculateurs connus**, pas tous les GPU vendus.
- **Le recyclage n'est pas compté**.
- **Les découvertes futures** sont prolongées à partir du passé (2000-2025) : une durée de réserves est un indicateur de
  tension, pas une date. Pour l'étain, les réserves annoncées ont baissé depuis 2000, d'où moins d'années avec la
  tendance qu'à réserves figées.

## 7. Figures

| Fichier | Contenu |
| --- | --- |
| `figures/gpu_1_rythme_puces.png` | Puces mises en service chaque année (échelle log) et tendance |
| `figures/gpu_2_part_production.png` | Part de la production mondiale 2024 demandée par les puces, et projection à +60 %/an |
| `figures/gpu_3_epuisement.png` | Années avant épuisement de chaque métal selon le rythme des GPU, sans et avec découvertes |
