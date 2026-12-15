# Plafonds USGS pour le cuivre et le palladium (rapport MCS 2025)

Source unique : `donnees/usgs_mcs_anciens/mcs2025.pdf` (USGS, *Mineral Commodity Summaries 2025*).

Ce document relève les chiffres dont on a besoin pour la séance 4 (`docs/CONSIGNES_SEANCE_4.md`) : les **plafonds**
(ressources mondiales estimées), mais aussi l'extraction et les réserves données dans le même PDF.

> **Attention aux numéros de page.** Les pages indiquées ici sont celles du **fichier PDF** (celles qu'on tape dans le
> lecteur). Le numéro imprimé en bas de la page est plus petit de 4 (le PDF commence par des pages sans numéro).

---

## 1. Pourquoi a-t-on besoin d'un plafond ?

Dans le modèle principal, les ajouts aux réserves sont **proportionnels à l'extraction** (`ajouts = k × extraction`).
Sans limite, les réserves grossiraient à l'infini, ce qui est physiquement impossible : on ne peut pas découvrir plus de
métal qu'il n'en existe dans la croûte terrestre.

L'USGS donne, pour certains métaux, une estimation des **ressources mondiales** (« World Resources ») : tout le métal
qu'on pense pouvoir un jour extraire, **déjà découvert ou non**. C'est ce chiffre qui sert de plafond.

Différence entre les deux notions :

| Notion | Ce que c'est |
| --- | --- |
| **Réserves** | Ce qu'on a trouvé **et** qu'on peut extraire de façon rentable aujourd'hui |
| **Ressources** | Tout ce qui existe probablement, y compris ce qui n'est pas encore découvert ou pas encore rentable. Toujours plus grand que les réserves |

---

## 2. Cuivre : page 69 du PDF (page 65 imprimée)

### Le plafond (section « World Resources »)

Citation exacte :

> « The most recent U.S. Geological Survey assessment of global copper resources indicated that, as of 2015, identified
> resources contained 1.5 billion tons of unextracted copper (2.1 billion tons when past production of 0.6 billion tons
> is included) and undiscovered resources contained an estimated 3.5 billion tons of copper. »

Traduction : selon la dernière évaluation de l'USGS, en 2015, les ressources identifiées contenaient 1,5 milliard de
tonnes de cuivre non extrait (2,1 milliards si on compte les 0,6 milliard déjà produits), et les ressources non
découvertes contenaient environ 3,5 milliards de tonnes.

| Élément | Valeur |
| --- | --- |
| Ressources identifiées, non extraites | 1,5 Gt |
| Ressources non découvertes | 3,5 Gt |
| **Plafond retenu** | **1,5 + 3,5 = 5 Gt = 5 000 000 000 t** |
| **Année du plafond** | **2015** |

**Pourquoi on ne prend pas 2,1 Gt** : ce chiffre ajoute les 0,6 Gt **déjà extraites** avant 2015. Or le plafond doit
compter ce qui **reste** à extraire. On garde donc 1,5 Gt.

**Conséquence pour le calcul** : comme le plafond date de 2015, tout le cuivre extrait depuis 2016 doit être retiré.
C'est pour ça que le compteur « déjà extrait » démarre à : extraction 2016-2024 (Our World in Data) + 23 Mt (2025).

### Extraction et réserves (tableau « World Mine Production and Reserves »)

Les chiffres du tableau sont en **milliers de tonnes** (kt).

| | 2023 | 2024 (estimé) |
| --- | --- | --- |
| Extraction minière mondiale | 22 600 kt = **22,6 Mt** | 23 000 kt = **23 Mt** |
| Réserves mondiales | | 980 000 kt = **980 Mt** |

---

## 3. Palladium (platinoïdes) : page 141 du PDF (page 137 imprimée)

### Le plafond (section « World Resources »)

Citation exacte :

> « World resources of PGMs are estimated to total more than 100 million kilograms. The largest resources and reserves
> are in the Bushveld Complex in South Africa. »

Traduction : les ressources mondiales de platinoïdes (PGM) sont estimées à plus de 100 millions de kilogrammes. Les plus
grandes ressources et réserves se trouvent dans le complexe du Bushveld, en Afrique du Sud.

| Élément | Valeur |
| --- | --- |
| **Plafond retenu** | **100 000 000 kg = 100 000 t** |
| **Année du plafond** | **fin 2024** (rapport publié début 2025) |

Trois remarques :

1. **C'est un minimum** (« more than ») : le vrai chiffre est plus grand. Le plafond est donc prudent, ce qui explique
   que le palladium sans GPU tienne 158 ans avec le plafond, contre 240 ans avec l'ancien modèle à ajouts constants (devenu un test de robustesse).
2. **Le chiffre couvre tous les platinoïdes** (platine, palladium, rhodium, etc.), pas le palladium seul. L'USGS ne
   donne pas de chiffre séparé pour le palladium. C'est pour ça que le modèle travaille sur platine + palladium.
3. **Conséquence pour le calcul** : comme le plafond date de fin 2024, le compteur « déjà extrait » démarre seulement à
   l'extraction de 2025, soit 360 t.

### Extraction et réserves (tableau « World Mine Production and Reserves »)

Les chiffres du tableau sont en **kilogrammes**.

| | 2023 | 2024 (estimé) |
| --- | --- | --- |
| Extraction de palladium | 208 000 kg = **208 t** | 190 000 kg = **190 t** |
| Extraction de platine | 179 000 kg = **179 t** | 170 000 kg = **170 t** |
| **Platine + palladium** | **387 t** | **360 t** |
| Réserves de platinoïdes | | > 81 000 000 kg = **plus de 81 000 t** |

---

## 4. Récapitulatif pour le code (`PLAFONDS` dans `code/gpu_minerais.py`)

| Métal | Plafond | Année du plafond | « Déjà extrait » au départ | Source |
| --- | --- | --- | --- | --- |
| Cuivre | 5 000 000 000 t | 2015 | extraction 2016-2024 (OWID) + 23 Mt (2025) | USGS MCS 2025, p. 69 du PDF |
| Palladium (platinoïdes) | 100 000 t | fin 2024 | 360 t (2025) | USGS MCS 2025, p. 141 du PDF |

Exemple de dictionnaire (dans le code, la forme retenue est
`PLAFONDS = {"Cuivre": (5.0e9, 2015, "production_copper_mine_tonnes"), "Palladium": (100_000.0, 2024, None)}`) :

```python
PLAFONDS = {
    "cuivre": {
        "plafond_t": 5_000_000_000,   # 1,5 Gt identifiées + 3,5 Gt non découvertes
        "annee": 2015,
        "source": "USGS MCS 2025, p. 69 du PDF, World Resources",
    },
    "palladium": {
        "plafond_t": 100_000,         # « plus de 100 millions de kg » de platinoïdes (un minimum)
        "annee": 2024,
        "source": "USGS MCS 2025, p. 141 du PDF, World Resources",
    },
}
```

Rappel de la règle appliquée chaque année :

```
réserves(t) + tout ce qui a été extrait depuis l'année du plafond  ≤  plafond
```

---

## 5. Remarques et limites

- **23 Mt et 360 t** : ce sont les chiffres **2024** du rapport MCS 2025. Vérifié depuis : le script prend
  l'extraction 2025 (`x.extraction_bilan_2025_t`) dans l'USGS 2026, qui donne les mêmes valeurs (cuivre 23 Mt ;
  platine + palladium 360 t).
- **Le plafond du cuivre date de 2015** : c'est la dernière évaluation mondiale de l'USGS. Elle a dix ans.
- **Le plafond du palladium est un minimum** : les résultats « plafonnés » pour le palladium sans GPU (158 ans) sont
  donc pessimistes ; au rythme récent des puces, le plafond change peu le résultat (45 ans).
- **Argent et étain** : l'USGS ne donne pas de chiffre total (seulement « ressources étendues »), donc pas de plafond
  possible pour ces deux métaux.
