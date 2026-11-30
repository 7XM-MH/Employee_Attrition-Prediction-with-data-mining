# Règles d'association et surveillance de dérive

> Complément « Technical ML Core » : extraction de règles d'association sur les
> 12 variables explicatives et surveillance de la distribution des probabilités
> de départ. Aucune cible ni identifiant n'entre dans ces deux analyses, et
> aucune décision RH réelle n'est visée.

Sources : [`src/association_rules.py`](../src/association_rules.py),
[`src/drift.py`](../src/drift.py),
[`scripts/run_association_rules.py`](../scripts/run_association_rules.py),
[`scripts/monitor_drift.py`](../scripts/monitor_drift.py),
[`results/association_rules.csv`](../results/association_rules.csv),
[`results/drift_report.csv`](../results/drift_report.csv),
[`reports/figures/43_association_rules.png`](../reports/figures/43_association_rules.png),
[`reports/figures/44_drift_probabilities.png`](../reports/figures/44_drift_probabilities.png).

---

## 1. Règles d'association

### 1.1 Discrétisation déterministe

Les transactions ne contiennent que les 12 colonnes de `FEATURE_COLS`.
`EmployeeID` et `Attrition` sont explicitement retirés avant toute lecture,
même si l'appelant transmet le dataframe brut complet.

| Famille | Colonnes | Item produit | Exemple |
|---|---|---|---|
| Quantitative (5) | `Age`, `YearsAtCompany`, `MonthlyIncome`, `DistanceFromHome`, `TrainingHoursLastYear` | `q` classes quantile, libellées `Q1` … `Qq` | `MonthlyIncome=Q4` |
| Ordinale (4) | `JobLevel`, `JobSatisfaction`, `WorkLifeBalance`, `PerformanceRating` | valeur entière conservée | `JobLevel=4` |
| Binaire (2) | `OverTime`, `PromotionLast5Years` | `0` / `1` | `OverTime=1` |
| Nominale (1) | `Department` | modalité exacte, après `strip()` | `Department=Sales` |

Paramètres figés : `q = 4`, `min_support = 0,05`, `min_confidence = 0,10`,
`max_rules = 100`. Les bornes des classes quantitatives sont calculées par
quantiles sur le jeu fourni, puis converties en libellés : le résultat est
reproductible et ne dépend pas de l'ordre des lignes (vérifié par un test qui
mélange le dataframe avec une graine fixe). Les valeurs manquantes deviennent
l'item explicite `Colonne=Missing`.

### 1.2 Métriques

Pour une règle `A → B` :

- `support = P(A ∩ B)` ;
- `confidence = P(B | A) = support / support(A)` ;
- `lift = confidence / support(B)`.

Seules les paires d'items issues de **deux variables différentes** sont
testées, afin d'éviter les règles triviales entre quantiles d'une même colonne.
Le tri est `lift`, `confidence`, `support`, puis ordre alphabétique, ce qui
garantit un classement stable.

### 1.3 Résultats réellement produits

Exécution : `python scripts/run_association_rules.py` sur
`data/raw/Employee_Attrition_DataSet.csv` (10 000 lignes).

| Indicateur | Valeur observée |
|---|---|
| Règles retenues | 100 |
| Lift maximal | 3,4513 |
| Confiance moyenne | 0,4131 |

Top 3 (lift) :

| Antécédent | Conséquent | Support | Confiance | Lift |
|---|---|---:|---:|---:|
| `JobLevel=4` | `MonthlyIncome=Q4` | 0,1198 | 0,8625 | 3,4513 |
| `MonthlyIncome=Q4` | `JobLevel=4` | 0,1198 | 0,4794 | 3,4513 |
| `JobLevel=4` | `YearsAtCompany=Q4` | 0,1078 | 0,7761 | 3,3238 |

Lecture prudente : ces règles décrivent des co-occurrences structurelles
(niveau hiérarchique ↔ revenu ↔ ancienneté). Elles ne mesurent pas un lien
causal avec le départ et ne doivent pas être utilisées comme telles.

---

## 2. Surveillance de dérive (concept drift)

### 2.1 Principe

`src/drift.py` compare deux distributions de probabilités de la classe `Yes`,
calculées par `predict_proba` du bundle en service. La fonction
`probability_yes()` retire `EmployeeID` et `Attrition` avant l'appel et ne
conserve que les 12 features canoniques dans l'ordre attendu par le pipeline.

| Contrôle | Définition | Seuil d'alerte |
|---|---|---|
| PSI (Population Stability Index) | `Σ (courant − référence) · ln(courant / référence)` sur 10 tranches apprises sur la référence | `>= 0,20` |
| KS à deux échantillons | `scipy.stats.ks_2samp` sur les scores | `p < 0,05` |

Les tranches du PSI sont apprises sur la distribution de référence et figées ;
un petit terme epsilon (`1e-6`) évite les divisions par zéro. L'alerte finale
est le `OU` logique des deux tests. Les deux seuils et les effectifs sont
également écrits dans `results/drift_report.csv` pour rendre la décision
auditable.

### 2.2 Résultat réellement produit

Exécution : `python scripts/train_pipeline.py` puis
`python scripts/monitor_drift.py`. Le bundle retenu est `DecisionTree` (CV F1 =
0,1367), avec un seuil de décision inchangé à `0,5`.

| Champ | Valeur observée |
|---|---:|
| PSI | 0,001053 |
| Seuil PSI | 0,20 |
| Statistique KS | 0,007125 |
| p-value KS | 0,999997 |
| Alpha | 0,05 |
| Alerte PSI / KS / globale | `False` / `False` / `False` |
| Effectifs référence / courant | 8 000 / 2 000 |
| Moyenne référence / courant | 0,091015 / 0,091707 |

La référence et la fenêtre courante sont deux moitiés déterministes
(`train_test_split`, `test_size = 0,20`, graine 42) du même jeu statique. Il
s'agit donc d'un **contrôle de bon fonctionnement** du mécanisme, pas d'une
preuve d'absence de dérive en production. Pour un suivi réel, il faut remplacer
la fenêtre courante par un lot daté collecté après la mise en service, puis
relancer le même script et comparer les scores dans le temps.

### 2.3 Limites

- Le PSI et le KS surveillent la **dérive des scores**, pas directement la
  dérive de la relation entre features et cible (concept drift au sens strict).
- Avec une classe minoritaire à 9 %, les probabilités sont très concentrées
  près de 0 : le KS est peu sensible aux petites variations et le PSI doit être
  privilégié.
- Aucune alerte n'est déclenchée sur les données fournies ; le rapport ne
  prétend pas valider un comportement futur.

---

## 3. Comment régénérer

```bash
python scripts/train_pipeline.py        # bundle requis pour le drift (seuil 0,5)
python scripts/run_association_rules.py # results/association_rules.csv + figure 43
python scripts/monitor_drift.py         # results/drift_report.csv + figure 44
python -m pytest tests -q               # 88 tests attendus
```

Ordre important : `scripts/train_models.py` (analyse étendue) réécrit
`models/best_model.joblib` avec son propre seuil optimisé. Si vous l'exécutez
aussi, relancez `train_pipeline.py` **en dernier** pour restaurer le bundle
applicatif au seuil contractuel `0,5`, puis régénérez le rapport de dérive.

Aucun PDF n'est régénéré dans cette PR : les trois rapports versionnés dans
`docs/` restent inchangés.
