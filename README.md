# SAE Sciences des données : les minerais des puces d'IA

Master, Université d'Artois. Groupe 1 : Malik Zouichene, Quentin Pellosse, Gaspard Ternoy.
Défi ADEME « L'impact environnemental de l'IA générative » :
https://defis.data.gouv.fr/defis/limpact-environnemental-de-lia-generative

**Sujet** : les métaux non renouvelables contenus dans les puces d'IA (GPU). On ne compte que le matériel, pas les
bâtiments.
**Question** : au rythme actuel de l'IA, dans combien d'années les réserves de cuivre et de palladium seraient-elles
épuisées ? (Les autres métaux des GPU sont aussi calculés.)

| Partie | Question |
| --- | --- |
| Les puces | Combien de puces d'IA sont produites chaque année, renouvellement compris (durée de vie d'environ 5 ans) ? |
| Les métaux | Combien de chaque métal dans une puce, et quelle part de la production mondiale ? |
| Les réserves | Comment évoluent les réserves : réserves + découvertes − extraction, année par année ? |
| Combien de temps | Dans combien d'années seraient-elles épuisées, selon cinq scénarios de croissance des puces ? |
| La validation | La méthode, appliquée en 2004 et en 2009, aurait-elle bien prédit la suite ? |
| La robustesse | Le résultat tient-il avec d'autres hypothèses (ajouts constants, extraction hors IA constante) ? |

**Conclusion** : deux métaux résument l'effet des puces d'IA, le palladium (le plus touché en proportion) et le cuivre
(le plus utilisé en quantité). Les puces vendues en 2024 en prennent 0,7 % et 0,05 % de la production mondiale. Si leur
nombre arrête de croître, les réserves ne bougent presque pas. Au rythme récent (+24 % par an), alors que l'extraction
n'augmente que de 0,7 % par an (platinoïdes) et 2,4 % par an (cuivre), elles demanderaient autant que tout le reste de
l'économie vers 2050 pour le palladium et vers 2067 pour le cuivre, et les réserves seraient épuisées en 45 ans pour le
palladium (au moins 158 sans IA) et 52 ans pour le cuivre (75 sans IA). Le problème vient donc d'abord de la vitesse
des mines, puis du stock : ce n'est pas l'IA d'aujourd'hui qui pose problème, c'est sa croissance.
Le modèle principal utilise des découvertes proportionnelles à l'extraction, plafonnées par les ressources USGS : c'est
celui qui prédit le mieux les réserves passées. Le résultat tient avec d'autres hypothèses (47 à 52 ans pour le cuivre,
45 ans pour le palladium).
Détail dans [`ANALYSE_GPU_MINERAIS.md`](ANALYSE_GPU_MINERAIS.md), sections 5.7 et 6.

## Les données (`donnees/`)

Les jeux de données et la mesure de laboratoire, téléchargés en octobre et novembre 2026. Le dépôt est public : chaque
source est citée avec sa licence ci-dessous ; certaines n'indiquent pas de licence (LLM-Perf).

| Fichier | Source | Contenu | Licence |
| --- | --- | --- | --- |
| `epoch_gpu_clusters.csv` | [Epoch AI, GPU Clusters](https://epoch.ai/data/gpu-clusters) | 482 supercalculateurs d'IA : date, pays, puissance (MW), nombre de puces | CC BY |
| `epoch_ml_hardware.csv` | [Epoch AI, Machine Learning Hardware](https://epoch.ai/data/machine-learning-hardware) | Puces d'IA : date, performance, consommation | CC BY |
| `composition/` | [Falk et al. (2025)](https://arxiv.org/abs/2509.00093), [données](https://github.com/sophia-falk/more-than-carbon) | Composition élémentaire mesurée (ICP-OES) d'une carte NVIDIA A100 démontée : 34 éléments, en grammes. `composition_a100.csv` et `composition_a100_total.csv` sont extraits du fichier Excel par `extraire_composition_a100.py` | CC BY-SA 4.0 (à citer, et fichiers dérivés sous la même licence) |
| `usgs_mcs2026_commodities.csv` | [USGS, Mineral Commodity Summaries 2026](https://www.usgs.gov/data/mineral-commodity-summaries-2026-data-release) | Réserves et production mondiales des minerais en 2025 | Domaine public |
| `usgs_mcs_anciens/` et `usgs_reserves_historique.csv` | USGS, éditions 2000, 2005, 2010, 2015, 2020 et 2025 | Réserves restantes et production mondiales de 9 minerais et des platinoïdes, relevées dans chaque édition (avec l'extraction, elles donnent les ajouts aux réserves : découvertes et réévaluations) | Domaine public |
| `owid_minerals.parquet` | [Our World in Data, minerais](https://ourworldindata.org/explorers/minerals) (d'après USGS et BGS) | Extraction mondiale de chaque minerai depuis 1900 | CC BY |
| `energie/eia_extrait.csv` | [EIA, données internationales](https://www.eia.gov/opendata/bulk/INTL.zip) | Production mondiale de charbon et de gaz (tonnes, m³, énergie), réserves de charbon, électricité nucléaire. Extrait par `extraire_eia.py` du fichier complet (129 Mo, à télécharger dans `energie/eia/`) | Domaine public |
| `energie/owid_*-proved-reserves.csv` | Our World in Data, d'après l'EIA | Réserves de gaz et de pétrole 1980-2021, de charbon 2008-2023, par pays | CC BY |
| `ember_production.parquet`, `ember_intensite_carbone.csv` | [Ember, Yearly Electricity Data](https://ember-energy.org/data/yearly-electricity-data/) | Électricité par source et CO2 par kWh, par pays | CC BY 4.0 |
| `atlas_datacenters.json` | [ATLAS, Global Data Center Map](https://github.com/Ringmast4r/Global-Data-Center-Map) | 18 110 data centers dans 116 pays (nom, ville, pays), sans dates | Libre, avec attribution |
| `llm_perf.parquet`, `tailles_hf.csv` | [LLM-Perf Leaderboard](https://huggingface.co/datasets/optimum-benchmark/llm-perf-leaderboard), [API Hugging Face](https://huggingface.co/docs/hub/api) | Mesures d'énergie par capteur de 79 IA ; leur taille exacte | Non indiquée ; conditions du site |
| `boavizta_serveur_8gpu.json` | [Boavizta API](https://github.com/Boavizta/boaviztapi) | Impact de fabrication estimé d'un serveur à 8 cartes graphiques (piste mise de côté) | AGPL |
| `gpu_clusters_filtre.csv` | Epoch AI, filtré par Quentin (`code/Data.py`), année de mise en service ajoutée (`code/S3/ajout_annee.py`) | 9 colonnes sur 57 | CC BY |
| `gpu_clusters_renouvellement.csv` | Epoch AI, calculé par `code/S3/renouvellement_puces.py` | Puces des supercalculateurs avec leurs remplacements, par année | CC BY |

### Hypothèse de l'analyse des bâtiments (mise de côté, branche `analyse-cuivre`)

**Cuivre par MW de data center : 20 t** (fourchette 8 à 40 t). Aucun jeu de données ne la donne : un seul site mesuré
(Microsoft Chicago, 2009, 27 t/MW) et des estimations de cabinets. 20 t est la valeur la plus basse compatible avec S&P
Global (20 à 40 t) et le contrôle déduit de l'AIE (11 à 24 t). Toutes les sources sont dans
`donnees/cuivre_par_mw/sources_cuivre_par_mw.csv`.

## Sources testées et écartées

- `data_center_hybrid.csv` (dépôt amar-1208) et le dépôt tanayhan689, qui l'utilise : copie d'ATLAS avec des
  consommations simulées, sans source (chaque site recopié de 2019 à 2025, puissance qui croît d'un pourcentage fixe,
  sites construits en 2025 présents dès 2019).
- Compar:IA : son énergie est calculée par une formule, pas mesurée.
- Open LLM Leaderboard et Global Carbon Budget : utiles mais secondaires, retirés pour garder un projet lisible.
- Berkeley Lab (rapport 2024) : un rapport, pas un jeu de données ; cité seulement pour situer.

## Le code (`code/`)

Premiers pré-traitements d'Epoch AI (Quentin) : `Data.py` (filtrage des colonnes), `Calcul.py` (statistiques
descriptives), `graph.py` (nombre de supercalculateurs par pays).

Analyse des minerais des GPU : `gpu_minerais.py` (ventes de puces d'Epoch AI, rythme des supercalculateurs, parc de
puces avec renouvellement, métaux de l'A100, part de la production mondiale, bilan annuel des réserves : réserves + ajouts − extraction, selon le rythme des GPU), à lancer depuis la racine avec `python code/gpu_minerais.py`.
Explication complète, relations et limites dans `ANALYSE_GPU_MINERAIS.md` ; figures dans `figures/gpu_*.png`, chiffres
dans `resultats/gpu_minerais.json` et `resultats/reserves_ajouts.csv`. Les figures du rapport final, renumérotées et
mises en forme, sont dans `figures_rapport/`. Données ajoutées pour cette analyse : `donnees/epoch_ventes_puces/` (Epoch AI, ventes de
puces d'IA, CC BY 4.0) et `donnees/duree_de_vie/sources_duree_de_vie.csv` (durée de vie des puces, avec les sources).
Le même script contient le modèle principal du cuivre et du palladium (découvertes proportionnelles à l'extraction,
plafonnées par les ressources USGS : fonctions `bilan_plafonne` et `principal`, section « 4 ter » de la sortie) et les
deux tests de robustesse (ajouts constants, extraction hors IA constante : section « 4 quater », figure
`gpu_8_robustesse.png`). Code nettoyé et commenté par Quentin (décembre 2026), résultats inchangés.

Séance 3 (`code/S3/`) : nuages de points et régressions linéaire et polynomiale des mises en service
(`nuages_point.py`, `nuages_point_polynomial.py`), régression log-linéaire des réserves par minerai
(`nuages_reserves_par_minerai.py`, `nuage_reserves_minerais.py`), renouvellement des puces des supercalculateurs
(`renouvellement_puces.py`, `graphique_renouvellement.py`).

## Les documents (`docs/`)

- `CONSIGNES_SEANCE_4.md` : la marche à suivre des deux tests de robustesse (pourquoi, données, calcul, code, résultats
  attendus).
- `Rapport_final_v1.docx` et `Rapport_final_v2.docx` : versions de travail du rapport final (la v2 avec le modèle à
  découvertes proportionnelles). Le rapport rendu a été mis en forme par Gaspard à partir de ces versions.
- `PLAFONDS_USGS_2025.md` : les ressources mondiales du cuivre et des platinoïdes relevées dans le rapport USGS 2025,
  avec les citations et les pages.
