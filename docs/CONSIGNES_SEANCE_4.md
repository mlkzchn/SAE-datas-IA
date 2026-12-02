# Séance suivante : des ajouts proportionnels à l'extraction, plafonnés par les ressources USGS

## Pourquoi

Dans le modèle actuel, on ajoute chaque année **la même quantité** aux réserves (ajouts moyens 1999-2025, par exemple
42,5 Mt par an pour le cuivre). La validation sur le passé (section 5.6 de `ANALYSE_GPU_MINERAIS.md`) montre que c'est
pessimiste : en réalité, **on découvre plus quand on extrait plus** (cuivre : −24 % d'erreur en 2024 avec des ajouts
constants, −1 % avec des ajouts proportionnels).

Mais des ajouts proportionnels seuls font grossir les réserves à l'infini : en 2066, les réserves de cuivre
dépasseraient déjà tout le cuivre que l'USGS estime exister. On les **plafonne** donc avec les ressources mondiales
estimées par l'USGS.

**Question** : nos résultats changent-ils avec cette deuxième hypothèse ? On ne le fait que pour le **cuivre** et le
**palladium** : pour l'argent et l'étain, l'USGS ne donne pas de chiffre total (« ressources étendues »).

## Les données (toutes déjà dans le dépôt)

| Donnée | Où | Valeur |
| --- | --- | --- |
| Rapport ajouts / extraction (k) | `resultats/reserves_ajouts.csv` : somme de `ajouts_t` / somme de `extraction_t`, par minerai | cuivre 2,375 ; platinoïdes 1,523 |
| Ressources mondiales du cuivre | `donnees/usgs_mcs_anciens/mcs2025.pdf`, page 69 du PDF, « World Resources » | 1,5 Gt identifiées non extraites + 3,5 Gt non découvertes = **5 Gt**, état **2015** |
| Ressources mondiales des platinoïdes | même PDF, page 141, « World Resources » | « plus de 100 millions de kg » = **100 000 t** (un minimum), état **fin 2024** |
| Extraction du cuivre 2016-2024 | `donnees/owid_minerals.parquet`, `production_copper_mine_tonnes`, `country == "World"` | à additionner |
| Extraction 2025 | déjà dans le script : `x.extraction_bilan_2025_t` | cuivre 23 Mt ; platinoïdes 360 t |

## Le calcul

Le plafond compte tout ce qui reste à extraire depuis l'année du plafond, réserves comprises. Chaque année, on vérifie
donc :

```
réserves(t) + tout ce qui a été extrait depuis l'année du plafond  ≤  plafond
```

Le bilan de chaque année devient :

```
ajouts(t)   = k × extraction du reste du monde(t)
ajouts(t)   = au plus : plafond − (réserves(t−1) + extrait depuis l'année du plafond)   (et jamais négatif)
réserves(t) = réserves(t−1) + ajouts(t) − extraction du reste du monde(t) − tonnes pour les puces(t)
```

- **Cuivre** : « extrait depuis l'année du plafond » commence à la somme de l'extraction 2016-2024 (Our World in Data)
  + 23 Mt (2025).
- **Palladium** : il commence à 360 t (extraction 2025 de platine + palladium), puisque le plafond date de fin 2024.
- Les puces ne créent pas d'ajouts : seule l'extraction du reste du monde entre dans `k × ...`.

## Où le mettre dans `code/gpu_minerais.py`

1. **Section 4**, juste après la fonction `bilan` (vers la ligne 258), ajouter une fonction `bilan_plafonne(x,
   ventes_proj, k, plafond, deja_extrait)`, construite comme `bilan` avec les trois lignes ci-dessus. Elle rend l'année
   où les réserves tombent à zéro (ou `None` au-delà de 300 ans).
2. Juste avant `res["sans_gpu"] = sans` (vers la ligne 309), ajouter :
   - un dictionnaire `PLAFONDS` avec, pour le cuivre et le palladium, le plafond, l'année du plafond et la source ;
   - le calcul de `k` pour les deux métaux à partir de `table_ajouts` ;
   - une boucle sur « sans GPU » et les 5 scénarios (durée de vie 5 ans), un `print` du tableau et
     `res["ajouts_plafonnes"] = ...` pour le JSON.
3. Relancer `python code/gpu_minerais.py` depuis la racine du dépôt.

## Les résultats attendus (pour vérifier votre code)

Années avant épuisement, durée de vie des puces 5 ans :

| | Sans GPU | 1. Parc stable | 2. +15 %/an | 3. +24 %/an | 4. +60 %/an | 5. Courbe en S |
| --- | --- | --- | --- | --- | --- | --- |
| Cuivre, plafonné | 75 | 75 | 69 | 52 | 24 | 75 |
| Cuivre, modèle actuel | 68 | 68 | 63 | 47 | 23 | 68 |
| Palladium, plafonné | 158 | 158 | 65 | 45 | 21 | 157 |
| Palladium, modèle actuel | 240 | 240 | 67 | 45 | 21 | 239 |

Si vous trouvez ces chiffres, le code est bon. Contrôle en plus : sans plafond (plafond infini), cuivre et palladium
sans GPU doivent donner « plus de 300 ans ».

## Ce qu'il faut écrire ensuite

- Dans `ANALYSE_GPU_MINERAIS.md`, une section **5.7** : pourquoi (la validation), les deux plafonds avec leur source
  (page du PDF), la formule, le tableau ci-dessus, et ce qu'on en conclut.
- Ce qu'on en conclut : avec une autre hypothèse, qui colle mieux au passé et respecte les limites physiques, les
  résultats sont proches (cuivre 52 ans au lieu de 47 au rythme récent, palladium 45 ans dans les deux cas). La
  conclusion ne dépend donc pas de l'hypothèse sur les découvertes.
- À dire dans les limites :
  - le plafond du palladium est un minimum (« plus de 100 millions de kg »), d'où 158 ans sans GPU au lieu de 240 ;
  - celui du cuivre date de 2015 ;
  - pas de plafond chiffré pour l'argent et l'étain.
- Dans le rapport : une phrase dans les résultats et une ligne dans les tests de robustesse.

## Répartition possible

- **Une personne** : relever les deux plafonds dans le PDF, vérifier les chiffres, écrire les sources.
- **Une personne** : coder `bilan_plafonne` et la boucle, retrouver le tableau attendu.
- **Une personne** : écrire la section 5.7 et la partie du rapport.

Travailler sur une nouvelle branche, puis fusionner sur `main` quand le tableau attendu est retrouvé.
