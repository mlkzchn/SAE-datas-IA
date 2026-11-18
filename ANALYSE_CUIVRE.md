# Analyse : le cuivre des data centers d'IA

Question : **au rythme actuel de l'IA, dans combien de temps les réserves de cuivre ne suffiront-elles plus, et quelle
part y prennent les data centers ?**

Tout se refait avec une commande, depuis la racine du dépôt :

```
python code/cuivre.py
```

Le script lit uniquement `donnees/`, écrit les figures dans `figures/` (fichiers `cuivre_*.png`) et tous les chiffres
dans `resultats/cuivre.json`. Bibliothèques : pandas, numpy, matplotlib, pyarrow (pour le fichier `.parquet`).

## 1. La chaîne de calcul

```
 Epoch AI (supercalculateurs d'IA)                       Composition d'une A100 (Falk et al.)
 MW et puces mis en service par année                    grammes de chaque métal par carte
        |                                                          |
        |---> rythme de croissance (+51 %/an)                      |
        |---> kW par puce (0,84) ------------------------------>   |
        |                                                          v
        |                                          MÉTAUX DANS LES PUCES = grammes x puces de 2024
        |                                          CUIVRE DES CARTES PAR MW = grammes de cuivre / kW par puce
        v
 CUIVRE DU BÂTIMENT = MW de 2024 x cuivre par MW (hypothèse 20 t, 8 à 40)
        |
        v
 Our World in Data (extraction depuis 1900)  +  USGS (réserves 2025, réserves des éditions 2000 à 2025)
        |
        v
 PART DE L'IA DANS LA PRODUCTION MONDIALE, puis ANNÉES AVANT QUE L'EXTRACTION CUMULÉE DÉPASSE LES RÉSERVES
```

## 2. Les données utilisées

| Fichier | Source | Ce qu'on en prend |
| --- | --- | --- |
| `donnees/epoch_gpu_clusters.csv` | Epoch AI, GPU Clusters (CC BY 4.0) | `First Operational Date`, `Power Capacity (MW)`, `Chip quantity (primary)` pour 482 supercalculateurs d'IA |
| `donnees/composition/composition_a100_total.csv` | Falk et al. 2025, *More than Carbon*, [arXiv 2509.00093](https://arxiv.org/abs/2509.00093), [dépôt](https://github.com/sophia-falk/more-than-carbon) (CC BY-SA 4.0) | Grammes de 34 éléments dans une carte NVIDIA A100, mesurés en laboratoire. Extraits du classeur Excel des auteurs par `donnees/composition/extraire_composition_a100.py` |
| `donnees/owid_minerals.parquet` | Our World in Data, d'après USGS et BGS (CC BY 4.0) | `production_copper_mine_tonnes` (et les autres métaux) pour le monde, de 1900 à 2024 |
| `donnees/usgs_mcs2026_commodities.csv` | USGS, Mineral Commodity Summaries 2026 (domaine public) | Production minière et réserves mondiales de cuivre en 2025 ; production de palladium en 2024 |
| `donnees/usgs_reserves_historique.csv` | Six éditions des rapports USGS (`donnees/usgs_mcs_anciens/`, 2000 à 2025) | Réserves annoncées chaque édition, relevées à la main dans les PDF |
| `donnees/cuivre_par_mw/sources_cuivre_par_mw.csv` | Rapports (S&P, AIE, BHP…) | Les fourchettes de cuivre par MW publiées, avec leur lien |

## 3. Étape par étape

### 3.1 Le rythme : Epoch AI

- On trie les supercalculateurs par date de mise en service et on cumule leur puissance.
- On fait une régression linéaire du **logarithme** de la puissance cumulée sur le temps (2019-2024) : la pente donne
  un taux de croissance annuel constant. L'intervalle vient d'un bootstrap (400 tirages).
- Résultat : **+51 % par an** (intervalle 49,5 à 52 %), la puissance double tous les **1,7 an**, R² = 0,97.
- **Robustesse** : le taux reste proche quelle que soit la période choisie.

| Période | Croissance | R² | Sites |
| --- | --- | --- | --- |
| 2010-2024 | +46 % | 0,97 | 401 |
| 2013-2024 | +47 % | 0,97 | 398 |
| 2016-2024 | +48 % | 0,98 | 393 |
| 2019-2024 | +51 % | 0,97 | 333 |
| 2022-2025 | +80 % | 0,92 | 169 |

- Les puces mises en service augmentent de **+60 % par an** (2014-2024). En 2024 : **846 372 puces** et **1 082 MW**.
- **Puces et puissance sont proportionnelles** : la médiane est de **0,84 kW par puce**. C'est ce qui permet de passer
  des puces aux MW, et inversement.

### 3.2 Les puces : la composition mesurée

Relation : **tonnes d'un métal = grammes par carte × nombre de puces de 2024 / 1 000 000**, comparées à la production
mondiale de 2024.

| Métal | g par carte | Tonnes (puces 2024) | Part de la production mondiale | Part de 1 % atteinte vers (+60 %/an) |
| --- | --- | --- | --- | --- |
| Cuivre | 1 377 | 1 166 | 0,005 % | 2035 |
| Étain | 20,3 | 17 | 0,006 % | 2035 |
| Nickel | 11,1 | 9 | 0,0003 % | 2042 |
| Zinc | 1,18 | 1 | < 0,0001 % | 2049 |
| Argent | 0,55 | 0,5 | 0,002 % | 2037 |
| Palladium | 0,20 | 0,17 | 0,078 % | 2029 |
| Or | 0,043 | 0,04 | 0,001 % | 2039 |
| Cobalt | 0,016 | 0,01 | < 0,0001 % | 2050 |

Conclusion : **les puces pèsent peu** aujourd'hui. Le palladium est le seul dont la part grandit vite (0,08 % ; produit
en petite quantité, 217 t par an), mais ses réserves sont importantes.

### 3.3 La construction : le cuivre du bâtiment

- **Cuivre des cartes par MW** = 1 377 g / 0,84 kW par puce = **1,6 t de cuivre par MW**.
- **Cuivre du bâtiment par MW** : aucune base de données ne le donne. C'est **la seule hypothèse du projet** :
  **20 t par MW**, avec une fourchette de **8 à 40 t** (voir `donnees/cuivre_par_mw/sources_cuivre_par_mw.csv`) :
  8 à 10 t pour un data center classique (Skillings), 20 à 40 t pour un data center optimisé pour l'IA (S&P Global),
  26 à 27 t mesurées sur le centre Microsoft de Chicago (BHP, SFA Oxford), 27 à 33 t (Bloomberg), environ 11 t déduit
  de l'AIE. Une compilation (Thunder Said Energy) va jusqu'à 30 à 60 t ; on ne la retient pas comme borne haute. Ce cuivre est surtout dans l'installation électrique (câbles,
  barres de distribution, transformateurs, onduleurs, groupes électrogènes, refroidissement), dimensionnée selon la
  puissance : c'est pourquoi on le compte par MW et non par bâtiment.
- **Le bâtiment demande 12 fois plus de cuivre que les cartes.**
- Relation : **cuivre du bâtiment de 2024 = 1 082 MW × 20 t = 21 641 t**, soit **0,09 % du cuivre extrait en 2024**.
- Si les MW continuent d'augmenter de 51 % par an, cette part est multipliée par 1,51 chaque année :
  **part de l'année n = part 2024 × 1,51^(n − 2024)**.

| Cuivre par MW | Tonnes 2024 | Part 2024 | 1 % vers | 10 % vers |
| --- | --- | --- | --- | --- |
| 8 t | 8 656 | 0,04 % | 2032 | 2038 |
| **20 t (retenu)** | **21 641** | **0,09 %** | **2030** | **2035** |
| 40 t | 43 282 | 0,19 % | 2028 | 2034 |

### 3.4 Combien de temps : les réserves de cuivre

Données :
- réserves mondiales : **980 millions de t** ; production 2025 : **23 millions de t**, soit 43 ans au rythme constant ;
- l'extraction mondiale augmente de **+2,4 % par an** (régression sur 2000-2024, Our World in Data) ;
- les réserves annoncées augmentent aussi avec les découvertes : **+4,3 % par an** (éditions USGS 2000 à 2025). Depuis
  2000, on a extrait **1,3 fois** les réserves annoncées en 1999, et il en reste davantage.

Relation, pour chaque année n après 2025 :

```
extraction(n) = (production 2025 − cuivre des data centers 2024) × 1,024^n   (reste du monde)
              +  cuivre des data centers 2024 × (1 + r)^n                    (data centers d'IA, r = leur croissance)
réserves(n)   = 980 Mt × (1 + h)^n                                            (h = 0 ou 4,3 % avec découvertes)
```

On cherche la première année où **l'extraction cumulée dépasse les réserves**.

| Croissance des data centers d'IA | Réserves figées | Avec découvertes (20 t/MW) | 8 t/MW | 40 t/MW |
| --- | --- | --- | --- | --- |
| sans l'IA | 30 ans | plus de 300 ans | plus de 300 ans | plus de 300 ans |
| +15 %/an | 30 ans | 88 ans | 97 ans | 80 ans |
| +30 %/an | 27 ans | 41 ans | 45 ans | 38 ans |
| **+51 %/an (rythme actuel)** | 21 ans | **26 ans** | 28 ans | 24 ans |

Pourquoi le cuivre par MW change si peu le résultat : la croissance est exponentielle. Avec ×1,5 par an, diviser la
quantité par 2,5 (passer de 20 à 8 t/MW) ne fait gagner qu'environ 2 ans (1,5 × 1,5 ≈ 2,25).

## 4. Ce qu'on peut en conclure

- Les **puces** et l'**électricité** pèsent peu dans l'épuisement des ressources ; c'est le **cuivre de la
  construction** qui compte.
- Le problème n'est pas la quantité d'aujourd'hui (0,09 % du cuivre mondial) mais le **rythme** : environ 1 % vers 2030
  et 10 % vers 2035 si la croissance continue.
- Sans l'IA, les réserves de cuivre (avec les découvertes) tiennent plus de 300 ans ; au rythme actuel de l'IA, environ
  **26 ans** (24 à 28 selon le cuivre par MW).

## 5. Limites

- **Le cuivre par MW** est une hypothèse tirée de rapports, testée sur toute sa fourchette.
- **Tous les MW ne sont pas des bâtiments neufs** : une partie des clusters s'installe dans des data centers existants
  (moins de cuivre) ; le cuivre électrique, lui, suit bien la puissance.
- **Le recyclage n'est pas compté** : dans Epoch AI, aucun supercalculateur n'a encore de date de mise hors service, donc
  aucun cuivre n'a encore été récupéré ; il jouera plus tard.
- **Une seule carte mesurée** (A100, 2020) ; les cartes plus récentes peuvent contenir plus ou moins de métal.
- **Epoch AI ne recense que les supercalculateurs connus**, pas tous les data centers.
- **+51 % par an ne peut pas durer indéfiniment** ; les scénarios à +15 % et +30 % montrent ce que donne un
  ralentissement.
- **Les découvertes futures** sont prolongées à partir du passé (2000-2025) ; une durée de réserves est un indicateur de
  tension, pas une date.

## 6. Figures

| Fichier | Contenu |
| --- | --- |
| `figures/cuivre_1_rythme.png` | Puissance cumulée des supercalculateurs d'IA (échelle log) et tendance |
| `figures/cuivre_2_puces_mw.png` | Nombre de puces contre puissance, avec la médiane de 0,84 kW par puce |
| `figures/cuivre_3_composition_a100.png` | Grammes de chaque métal dans une A100 |
| `figures/cuivre_4_part_production.png` | Part de la production mondiale 2024 demandée (puces et bâtiment) |
| `figures/cuivre_5_construction.png` | Cuivre par MW (cartes contre bâtiment) et projection de la part |
| `figures/cuivre_6_reserves.png` | Années de réserves de cuivre selon la croissance de l'IA |
