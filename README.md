# SAE Sciences des données : la consommation de ressources des data centers

Master, Université d'Artois. Groupe 1 : Malik Zouichene, Quentin Pellosse, Gaspard Ternoy.
Défi ADEME « L'impact environnemental de l'IA générative » :
https://defis.data.gouv.fr/defis/limpact-environnemental-de-lia-generative

**Sujet** : la consommation de ressources non renouvelables par la construction et l'exploitation des data centers.
**Question** : au rythme actuel, est-ce tenable ?

| Partie | Question |
| --- | --- |
| Où et quand | Où sont les data centers, et à quel rythme en construit-on ? |
| L'exploitation | Qu'est-ce qui fait consommer l'électricité, et avec quel CO2 ? |
| La construction | Que coûte la fabrication du matériel ? |
| Les ressources | Combien de temps tiennent les réserves de minerais ? |

## Les données (`donnees/`)

Fichiers bruts, tels que téléchargés (octobre 2026). Dépôt privé : certaines sources demandent d'être citées ou
n'indiquent pas de licence.

| Fichier | Source | Contenu | Partie | Licence |
| --- | --- | --- | --- | --- |
| `atlas_datacenters.json` | [ATLAS, Global Data Center Map](https://github.com/Ringmast4r/Global-Data-Center-Map) | 18 110 data centers dans 116 pays (nom, exploitant, ville, pays), sans dates | Où et quand | Libre, avec attribution |
| `epoch_gpu_clusters.csv` | [Epoch AI, GPU Clusters](https://epoch.ai/data/gpu-clusters) | 482 supercalculateurs d'IA : date de mise en service, pays, nombre de puces, puissance (MW) | Où et quand, construction | CC BY |
| `lbnl_2024_datacenters.pdf` | [Berkeley Lab, 2024 United States Data Center Energy Usage Report](https://eta-publications.lbl.gov/sites/default/files/2024-12/lbnl-2024-united-states-data-center-energy-usage-report.pdf) | Électricité des data centers américains 2014-2023, prévision 2028 | Où et quand | Publication publique (DOE) |
| `ember_production.parquet` | [Ember, Yearly Electricity Data](https://ember-energy.org/data/yearly-electricity-data/) | Production d'électricité par source et par pays | Où et quand, exploitation | CC BY 4.0 |
| `ember_intensite_carbone.csv` | Ember (extrait du même fichier) | CO2 par kWh de chaque pays, dernière année disponible | Exploitation | CC BY 4.0 |
| `llm_perf.parquet` | [LLM-Perf Leaderboard](https://huggingface.co/datasets/optimum-benchmark/llm-perf-leaderboard) | Mesures d'énergie par capteur : 79 IA, plusieurs machines et compressions | Exploitation | Non indiquée |
| `open_llm.parquet` | [Open LLM Leaderboard](https://huggingface.co/datasets/open-llm-leaderboard/contents) | 4 576 IA : taille et durée d'exécution | Exploitation | Non indiquée |
| `tailles_hf.csv` | [API Hugging Face](https://huggingface.co/docs/hub/api) | Taille exacte (nombre de paramètres) des IA de LLM-Perf | Exploitation | Conditions du site |
| `epoch_ml_hardware.csv` | [Epoch AI, Machine Learning Hardware](https://epoch.ai/data/machine-learning-hardware) | Puces d'IA : date, performance, consommation | Exploitation (effet rebond) | CC BY |
| `boavizta_serveur_8gpu.json` | [Boavizta API](https://github.com/Boavizta/boaviztapi) | Impact de fabrication d'un serveur à 8 cartes graphiques : CO2, minerais, énergie primaire | Construction | Code AGPL, API publique |
| `usgs_mcs2026_commodities.csv` | [USGS, Mineral Commodity Summaries 2026](https://www.usgs.gov/data/mineral-commodity-summaries-2026-data-release) | Réserves et production mondiales des minerais | Ressources | Domaine public |

## Sources testées et écartées

- `data_center_hybrid.csv` (dépôt amar-1208) et le dépôt tanayhan689, qui l'utilise : copie d'ATLAS avec des
  consommations simulées, sans source (chaque site recopié de 2019 à 2025, puissance qui croît d'un pourcentage fixe).
- Compar:IA : son énergie est calculée par une formule, pas mesurée.
