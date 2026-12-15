# Séance 4 : deux tests de robustesse sur le cuivre et le palladium

> **Mise à jour (décembre 2026).** Ce document décrit la séance 4 telle qu'elle a été préparée. Depuis, le test 1
> (découvertes proportionnelles à l'extraction, plafonnées par l'USGS) est devenu le **modèle principal**, parce qu'il
> prédit le mieux les réserves passées ; l'ancien modèle (ajouts constants) est devenu un test. Résultats actuels au
> rythme récent : **52 ans pour le cuivre** (75 sans GPU) et **45 ans pour le palladium** (au moins 158 sans GPU).
> Les chiffres ci-dessous sont ceux de l'ancien modèle. Avec le modèle actuel, le test 2 (extraction hors IA constante)
> garde les découvertes proportionnelles plafonnées : cuivre 209 ans sans GPU et **52 ans** au rythme récent, palladium
> 277 ans sans GPU et **45 ans** (et non « plus de 300 » et 50 ans comme dans les parties 5 et 6). Le code des parties 4.1
> et 4.2 a été réorganisé : fonctions `bilan_plafonne` et `principal`, résultats dans `resultats/gpu_minerais.json` sous
> `modele_principal_cu_pd`, `test_ajouts_constants` et `test_extraction_hors_ia_constante`. Les phrases « ne s'épuisent
> jamais sans l'IA » (parties 6 et 7) ne valent plus : sans l'IA, les réserves tiennent plus de 200 ans.
> Détail dans `ANALYSE_GPU_MINERAIS.md`, section 5.7.

On ne change pas le modèle : on vérifie que **notre conclusion tient avec d'autres hypothèses**. Deux tests, seulement
sur nos deux métaux principaux, le cuivre et le palladium :

1. **Test 1** : les découvertes suivent l'extraction, dans la limite de ce que l'USGS estime exister au total.
2. **Test 2** (hypothèse du prof) : le reste de l'économie extrait chaque année autant qu'en 2025.

Répartition :

- **Quentin** : relever les plafonds de l'USGS. **Fait**, dans `docs/PLAFONDS_USGS_2025.md`, chiffres vérifiés.
- **Malik** : coder les deux tests et retrouver les résultats attendus. **Fait** : `code/gpu_minerais.py` (sections
  « 4 ter » et « 4 quater »), figure `figures/gpu_8_robustesse.png`, résultats identiques à la partie 5.
- **Section 5.7 de l'analyse** : **faite** dans `ANALYSE_GPU_MINERAIS.md` (avec la conclusion et les limites à jour).
- **Gaspard** : la partie du rapport 4, à partir de la section 5.7 et de la partie 7 ci-dessous.

Tout est sur `main` (branches `Seances3` et `Seances4` fusionnées).

---

## 0. Un mot important : extraction, pas consommation

Ce sont deux choses différentes :

| Notion | Ce que c'est | Cuivre en 2024 (USGS 2025, p. 69) |
| --- | --- | --- |
| **Extraction** (= production minière) | Le métal sorti des mines | 23 Mt |
| **Consommation** | Le métal utilisé par les usines, y compris le métal **recyclé** | proche de la production raffinée, 27 Mt |

L'écart vient surtout du recyclage : du métal consommé qui ne sort pas des mines.

**Notre modèle ne parle que d'extraction**, pour une raison simple : la question porte sur les **réserves**, c'est-à-dire
le métal **dans le sol**. Une seule chose les fait baisser : en sortir du métal. Le métal recyclé est consommé, mais il
ne touche pas aux réserves.

Image : les réserves sont un compte en banque. L'extraction est un **retrait**. La consommation est une **dépense**, payée
en partie par des retraits et en partie par l'argent déjà en poche (le recyclage). Le compte ne baisse qu'avec les
retraits.

Dans le rapport et l'analyse, il faut donc écrire **« extraction hors IA »**, pas « consommation hors IA ». L'hypothèse
du prof (« consommation hors IA constante ») se traduit par **« extraction hors IA constante »**, à condition que la part
du recyclage ne change pas.

On n'a d'ailleurs aucune donnée sur la consommation mondiale : l'USGS ne la donne que pour les États-Unis.

---

## 1. Ce qu'on a déjà : le modèle actuel

Chaque année, pour chaque métal :

```
réserves(t) = réserves(t−1) + découvertes − extraction hors IA(t) − extraction pour les puces(t)
```

| Élément | Hypothèse actuelle | Cuivre | Palladium (tous les platinoïdes) |
| --- | --- | --- | --- |
| Réserves de départ, fin 2025 | USGS 2026 | 980 Mt | 76 000 t |
| Découvertes | constantes : moyenne 1999-2025 | 42,5 Mt par an | 560 t par an |
| Extraction hors IA en 2025 | USGS 2026, moins les puces | 22,99 Mt (23 Mt − 13 202 t) | 358 t (360 t de platine + palladium − 2 t) |
| Extraction hors IA ensuite | **augmente** comme en 2000-2024 (régression log-linéaire) | +2,4 % par an | +0,7 % par an |
| Extraction pour les puces | puces à produire × grammes par carte (A100) | 1,38 kg par puce | 0,2 g par puce |

Résultats de l'ancien modèle : cuivre 68 ans sans GPU, **47 ans** au rythme récent (+24 %/an) ; palladium 240 ans sans GPU,
**45 ans** au rythme récent.

Deux hypothèses de ce modèle peuvent être discutées. On teste chacune.

---

## 2. Test 1 : découvertes proportionnelles, plafonnées par l'USGS

### Pourquoi

Le modèle actuel suppose qu'on découvre **la même quantité chaque année**. La validation sur le passé (section 5.6 de
`ANALYSE_GPU_MINERAIS.md`) montre que c'est pessimiste : en réalité, **plus on extrait, plus on cherche, plus on
trouve**. Prédites en 2009, les réserves de cuivre de 2024 sont sous-estimées de 24 % avec des découvertes constantes,
mais seulement de 1 % avec des découvertes proportionnelles à l'extraction.

Mais des découvertes proportionnelles **sans limite** font grossir les réserves à l'infini : en 2066, les réserves de
cuivre dépasseraient déjà tout le cuivre que l'USGS estime exister sur Terre. On ajoute donc un **plafond** : les
ressources mondiales estimées par l'USGS.

### Les données

| Donnée | Où | Valeur |
| --- | --- | --- |
| Rapport découvert / extrait (k), 1999-2025 | `resultats/reserves_ajouts.csv` : somme de `ajouts_t` / somme de `extraction_t` | cuivre 2,375 ; platinoïdes 1,523 |
| Ressources mondiales du cuivre | `donnees/usgs_mcs_anciens/mcs2025.pdf`, page 69 du PDF (65 imprimée), « World Resources » | 1,5 Gt identifiées non extraites + 3,5 Gt non découvertes = **5 Gt**, état **2015** |
| Ressources mondiales des platinoïdes | même PDF, page 141 (137 imprimée), « World Resources » | « plus de 100 millions de kg » = **100 000 t**, un minimum, état **fin 2024** |
| Extraction de cuivre 2016-2024 | `donnees/owid_minerals.parquet`, colonne `production_copper_mine_tonnes`, `country == "World"` | à additionner |

Détail des citations et des tableaux : `docs/PLAFONDS_USGS_2025.md` (Quentin).

Pourquoi seulement le cuivre et le palladium : ce sont nos deux métaux principaux, et l'USGS donne pour eux un total
utilisable. Pour l'argent et l'étain, il n'y a aucun chiffre ; pour le zinc, le plomb et le cobalt, le total ne compte
que ce qui est déjà identifié.

### Le calcul

Le plafond compte tout ce qui reste à extraire depuis l'année du plafond, réserves comprises. Chaque année :

```
découvertes(t) = k × extraction hors IA(t)
découvertes(t) = au plus : plafond − (réserves(t−1) + tout ce qui a été extrait depuis l'année du plafond)   (jamais négatif)
réserves(t)    = réserves(t−1) + découvertes(t) − extraction hors IA(t) − extraction pour les puces(t)
```

- **Cuivre** : « extrait depuis l'année du plafond » démarre à l'extraction 2016-2024 (Our World in Data) + 23 Mt (2025).
- **Palladium** : il démarre à 360 t (extraction 2025), puisque le plafond date de fin 2024.
- Les puces ne créent pas de découvertes : seule l'extraction hors IA entre dans `k × ...`.

---

## 3. Test 2 : extraction hors IA constante (hypothèse du prof)

### Pourquoi

Le modèle actuel fait **augmenter** l'extraction hors IA (+2,4 % par an pour le cuivre). Résultat : les réserves
s'épuisent **même sans l'IA** (68 ans pour le cuivre), et l'effet des puces se mélange à celui du reste de l'économie.

L'idée du prof : bloquer l'extraction hors IA au niveau de 2025. C'est un raisonnement « toutes choses égales par
ailleurs ». Si les réserves s'épuisent quand même, **c'est uniquement à cause des puces**. Ça isole l'effet de l'IA.

On garde les deux versions côte à côte :

| Version | Extraction hors IA | Ce qu'elle montre |
| --- | --- | --- |
| Tendance 2000-2024 (modèle actuel) | augmente : cuivre 23 Mt en 2025, 25,9 Mt en 2030, 32,8 Mt en 2040 | Le cas réaliste |
| Constante (hypothèse du prof) | 22,99 Mt chaque année pour le cuivre, 358 t pour les platinoïdes | L'effet de l'IA seule |

### Le calcul

Exactement le bilan actuel (fonction `bilan`), avec une seule différence : la croissance de l'extraction hors IA est
mise à **0**. Les découvertes restent celles du modèle actuel (moyenne 1999-2025).

---

## 4. Le code

Tout se passe dans `code/gpu_minerais.py`. Les numéros de ligne sont ceux de `main` au 02/12.

### 4.1 Ajouter la fonction du test 1, juste après la fonction `bilan` (avant `def annees`, vers la ligne 273)

```python
def bilan_plafonne(x, ventes_proj, k, plafond, deja_extrait, horizon=300):
    """Découvertes proportionnelles à l'extraction du reste du monde (k x extraction), sans dépasser les ressources
    mondiales estimées par l'USGS : réserves + tout ce qui a été extrait depuis l'année du plafond <= plafond."""
    gpu = lambda t: x.g_par_carte * ventes_proj[t] / 1e6
    reste = x.extraction_bilan_2025_t - gpu(2025)
    R, cum = x.reserves_t, deja_extrait
    for n in range(1, horizon + 1):
        e = reste * (1 + x.croissance_extraction) ** n
        aj = max(0.0, min(k * e, plafond - (R + cum)))
        R += aj - e - gpu(2025 + n)
        cum += e + gpu(2025 + n)
        if R <= 0:
            return n
    return None
```

### 4.2 Ajouter les deux tests juste avant la ligne `res["sans_gpu"] = sans` (vers la ligne 309)

```python
# Séance 4 : deux tests de robustesse sur le cuivre et le palladium (durée de vie des puces 5 ans)
METAUX_S4 = ["Cuivre", "Palladium"]
NOM_HIST = {v[0]: v[4] for v in METAUX.values()}

# Test 1 : découvertes proportionnelles à l'extraction, plafonnées par les ressources USGS (MCS 2025)
PLAFONDS = {"Cuivre": (5.0e9, 2015, "production_copper_mine_tonnes"),   # p. 69 : 1,5 + 3,5 Gt, état 2015
            "Palladium": (100_000.0, 2024, None)}                        # p. 141 : plus de 100 millions de kg
test1 = []
for mt in METAUX_S4:
    plafond, annee, col = PLAFONDS[mt]
    x = m.set_index("metal").loc[mt]
    t_ = table_ajouts[table_ajouts.minerai == NOM_HIST[mt]]
    k = t_.ajouts_t.sum() / t_.extraction_t.sum()            # découvert / extrait, 1999-2025
    deja = x.extraction_bilan_2025_t + (float(monde[col].loc[annee + 1:2024].sum()) if col else 0.0)
    ligne = {"metal": mt, "k": round(k, 3), "plafond_t": plafond,
             "sans GPU": bilan_plafonne(x, SANS_PUCE, k, plafond, deja)}
    for nom_s in SCEN:
        ligne[nom_s] = bilan_plafonne(x, proj[(nom_s, DUREE)][0], k, plafond, deja)
    test1.append(ligne)
test1 = pd.DataFrame(test1)
print("\n4 ter. Test 1 : découvertes proportionnelles, plafonnées par les ressources USGS :\n", test1.to_string(index=False))

# Test 2 : extraction hors IA constante (hypothèse du prof) ou selon sa tendance 2000-2024 (modèle actuel)
test2 = []
for mt in METAUX_S4:
    x = m.set_index("metal").loc[mt].copy()
    for hypothese, croissance in [("tendance 2000-2024", x.croissance_extraction), ("constante", 0.0)]:
        x["croissance_extraction"] = croissance
        ligne = {"metal": mt, "extraction hors IA": hypothese,
                 "sans GPU": bilan(x, SANS_PUCE, x.ajouts_moyens_t_an)[0]}
        for nom_s in SCEN:
            ligne[nom_s] = bilan(x, proj[(nom_s, DUREE)][0], x.ajouts_moyens_t_an)[0]
        test2.append(ligne)
test2 = pd.DataFrame(test2)
print("\n4 quater. Test 2 : extraction hors IA constante ou selon sa tendance :\n", test2.to_string(index=False))
res["seance4_test1_plafonnes"] = test1.to_dict(orient="records")
res["seance4_test2_hors_ia"] = test2.to_dict(orient="records")
```

Garder les noms `"Cuivre"` et `"Palladium"` avec majuscule : le code cherche les métaux par leur nom exact dans le tableau
du modèle.

### 4.3 Lancer, depuis la racine du dépôt

```
python code/gpu_minerais.py
```

---

## 5. Les résultats attendus (pour vérifier le code)

Années avant épuisement, durée de vie des puces 5 ans. Dans la sortie du script, `None` ou `NaN` veut dire « plus de 300
ans » (les réserves ne s'épuisent pas).

**Test 1, section « 4 ter »** :

| | Sans GPU | 1. Parc stable | 2. +15 %/an | 3. +24 %/an | 4. +60 %/an | 5. Courbe en S |
| --- | --- | --- | --- | --- | --- | --- |
| Cuivre, plafonné (k = 2,375) | 75 | 75 | 69 | 52 | 24 | 75 |
| Palladium, plafonné (k = 1,523) | 158 | 158 | 65 | 45 | 21 | 157 |

**Test 2, section « 4 quater »** :

| | Sans GPU | 1. Parc stable | 2. +15 %/an | 3. +24 %/an | 4. +60 %/an | 5. Courbe en S |
| --- | --- | --- | --- | --- | --- | --- |
| Cuivre, tendance 2000-2024 | 68 | 68 | 63 | 47 | 23 | 68 |
| Cuivre, constante | plus de 300 | plus de 300 | 77 | 50 | 23 | plus de 300 |
| Palladium, tendance 2000-2024 | 240 | 240 | 67 | 45 | 21 | 239 |
| Palladium, constante | plus de 300 | plus de 300 | 67 | 45 | 21 | plus de 300 |

Si vous trouvez ces chiffres, le code est bon. Les lignes « tendance 2000-2024 » doivent être identiques au modèle
actuel : c'est un contrôle.

---

## 6. Ce qu'on en conclut

Récapitulatif au rythme récent des puces (+24 %/an) :

| Années avant épuisement | Cuivre | Palladium |
| --- | --- | --- |
| Modèle actuel | 47 | 45 |
| Test 1 : découvertes proportionnelles, plafonnées | 52 | 45 |
| Test 2 : extraction hors IA constante | 50 | 45 |

1. **Les trois versions donnent presque la même chose** au rythme récent : 47 à 52 ans pour le cuivre, 45 ans pour le
   palladium. La conclusion ne dépend donc pas de nos hypothèses sur les découvertes ni sur le reste de l'économie.
2. **Le test 2 isole l'effet de l'IA** : si le reste de l'économie extrait toujours autant qu'en 2025, les réserves de
   cuivre et de palladium **ne s'épuisent jamais sans l'IA**, parce qu'on découvre plus qu'on n'extrait (cuivre :
   42,5 Mt découverts contre 23 Mt extraits par an). Avec les puces au rythme récent, elles tombent à zéro en 50 ans
   (cuivre) et 45 ans (palladium) : **dans ce cas, c'est l'IA seule qui épuise les réserves.**
3. **Si la croissance des puces s'arrête** (parc stable, courbe en S), les résultats restent ceux du cas sans GPU dans
   toutes les versions.

---

## 7. Ce qu'il faut écrire (Gaspard)

### Dans `ANALYSE_GPU_MINERAIS.md`, une section 5.7 « Deux tests de robustesse »

- Le mot juste : **extraction**, pas consommation, avec la phrase de la partie 0.
- **Test 1** : pourquoi (la validation), les deux plafonds avec leur source (page du PDF), la formule, le tableau.
- **Test 2** : pourquoi (isoler l'effet de l'IA, proposé par le prof), la formule (croissance mise à 0), le tableau.
- Le récapitulatif de la partie 6 et ce qu'on en conclut.

### Dans les limites (section 7 de l'analyse)

- Le plafond du palladium est un minimum (« plus de 100 millions de kg ») : d'où 158 ans sans GPU au lieu de 240.
- Le plafond du cuivre date de 2015.
- Pas de plafond utilisable pour l'argent et l'étain.
- Extraction hors IA constante : c'est une simplification pour isoler l'effet de l'IA, pas une prévision (en réalité,
  elle augmente depuis 2000).
- On n'a pas de données sur la consommation mondiale ni sur le recyclage : on suppose que la part du recyclage ne change
  pas.

### Dans le rapport 4

- Une phrase dans les résultats, par exemple : « Avec deux autres hypothèses (découvertes proportionnelles à
  l'extraction et plafonnées par les ressources USGS, ou extraction hors IA constante), on trouve presque les mêmes
  durées au rythme récent : 47 à 52 ans pour le cuivre, 45 ans pour le palladium. »
- La phrase forte du test 2 : « Si le reste de l'économie extrayait toujours autant qu'aujourd'hui, les réserves ne
  s'épuiseraient pas sans l'IA ; au rythme actuel de croissance des puces, l'IA suffirait à elle seule à les épuiser en
  une cinquantaine d'années. »

---

## 8. Les étapes Git

1. Partir de la branche de Quentin, qui contient déjà les plafonds :

```
git fetch origin
git checkout -b seance-4 origin/Seances4
```

2. Coder (partie 4), lancer, vérifier les résultats attendus (partie 5).
3. Pousser :

```
git add code/gpu_minerais.py resultats/gpu_minerais.json
git commit -m "Séance 4 : découvertes plafonnées et extraction hors IA constante (cuivre, palladium)"
git push origin seance-4
```

4. Fusionner sur `main` quand les résultats attendus sont retrouvés. Penser aussi à fusionner `Seances3`.
