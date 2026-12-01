# Architecture du projet

Ce document décrit l'organisation du dépôt, le flux de données et les contrats
techniques que tout contributeur doit préserver. Il complète
[`docs/PLAN_PROJET.md`](PLAN_PROJET.md), le registre `docs/TRACABILITE.md`
et le [`README.md`](../README.md).

---

## 1. Vue d'ensemble

Le projet est une chaîne de fouille de données complète :

```text
data/raw/*.csv
   │
   ├─ run_preprocessing.py ──► data/processed/ + models/preprocessor.joblib
   │
   ├─ train_pipeline.py ─────► models/best_model.joblib (bundle) + results/*.json
   ├─ train_models.py ───────► results/*.csv (analyse étendue, IC bootstrap)
   │
   ├─ run_outliers.py ───────► results/outliers_report.csv + figure 36
   ├─ run_unsupervised*.py ──► results/clustering_advanced.csv + figures 37-41
   ├─ run_explainability.py ─► results/explainability_top3.csv + figure 42
   ├─ run_association_rules.py ► results/association_rules.csv + figure 43
   ├─ monitor_drift.py ──────► results/drift_report.csv + figure 44
   ├─ compare_minkowski.py ──► results/minkowski_comparison.csv
   │
   ├─ generate_rapport.py ───► docs/Rapport_MiniProject.pdf
   │                           docs/Rapport_Projet.pdf (alias)
   └─ app/Home.py ───────────► console Streamlit de dix écrans
```

Aucune étape d'inférence ne réentraîne un modèle : la console lit les artefacts
versionnés et le bundle applicatif.

---

## 2. Rôles des dossiers

| Dossier | Rôle | Versionné |
|---|---|---|
| `data/raw/` | jeu brut synthétique | oui |
| `data/processed/` | jeux transformés | non (régénérés) |
| `src/` | logique métier, prétraitement, modèles, explicabilité | oui |
| `scripts/` | points d'entrée reproductibles | oui |
| `models/` | bundle et caches de recherche | caches seuls |
| `results/` | CSV de métriques et rapports | CSV oui, JSON non |
| `reports/figures/` | figures du rapport | oui |
| `notebooks/` | carnets d'analyse exécutés | oui |
| `app/` | console Streamlit | oui |
| `docs/` | documentation, rapport, captures | oui |
| `tests/` | suite pytest | oui |

Les fichiers `*.joblib`, `results/*.json` et `data/processed/*.csv` sont ignorés
par Git et recréés par les scripts.

---

## 3. Modules `src/`

| Module | Responsabilité |
|---|---|
| `preprocessing.py` | schéma, nettoyage, encodage, `ColumnTransformer`, `FEATURE_COLS` |
| `models.py` | Pipelines, grilles de recherche, bundle `{model, threshold}` |
| `evaluation.py` | métriques, seuil, bootstrap, matrices de confusion |
| `explainability.py` | explications SHAP locales, refus de la cible et de l'identifiant |
| `outliers.py` | Z-score, IQR, Isolation Forest, LOF |
| `unsupervised.py` | KMeans, PCA, agglomératif, DBSCAN, K-Medoids, DIANA |
| `association_rules.py` | discrétisation déterministe et règles support/confiance/lift |
| `drift.py` | PSI et test KS sur les probabilités `Yes` |
| `statistics.py`, `stats_tests.py` | statistiques descriptives et tests d'hypothèse |
| `metrics_report.py`, `optimization.py` | tableaux de métriques et optimisation du seuil |
| `app.py`, `utils.py` | compatibilité historique, ne pas étendre sans besoin |

---

## 4. Contrats ML à préserver

Toute modification doit conserver :

1. `No -> 0` et `Yes -> 1`.
2. Exactement **12** variables explicatives (`FEATURE_COLS`).
3. `EmployeeID` et `Attrition` exclus de `X`.
4. Un seul `Pipeline` scikit-learn par modèle (préprocesseur + classifieur).
5. La probabilité de la classe `Yes` renvoyée par `predict_proba`.
6. Les six clés du guide : `ZeroR`, `KNN`, `DecisionTree`, `RandomForest`,
   `NaiveBayes`, `SVM`.
7. Un bundle `{model, threshold, features, name, info}` chargeable par
   `src.models.load_bundle`, avec `threshold = 0.5` pour l'artefact applicatif.

Les contrats sont vérifiés par `tests/test_models.py`,
`tests/test_app_smoke.py` et `tests/test_audit_corrections.py`.

---

## 5. Ordre d'exécution recommandé

```bash
python scripts/run_preprocessing.py
python scripts/train_pipeline.py        # restaure le bundle applicatif au seuil 0,5
python scripts/run_outliers.py
python scripts/run_unsupervised.py
python scripts/run_unsupervised_advanced.py
python scripts/run_explainability.py
python scripts/run_association_rules.py
python scripts/monitor_drift.py
python scripts/compare_minkowski.py
python scripts/generate_rapport.py
python -m pytest tests -q
```

`scripts/train_models.py` réécrit `models/best_model.joblib` avec son propre
seuil optimisé. S'il est exécuté, relancer `scripts/train_pipeline.py` **en
dernier** avant de générer le rapport de dérive.

---

## 6. Ajouter une brique

1. Créer un module dans `src/` avec une fonction pure et déterministe.
2. Créer un script dans `scripts/` qui écrit un CSV dans `results/` et, si utile,
   une figure dans `reports/figures/`.
3. Ajouter un test dans `tests/` qui vérifie le contrat et le déterminisme.
4. Documenter dans `docs/` et mettre à jour le journal `docs/CHANGELOG.md`.
5. Ne jamais supprimer ni renommer un artefact existant ; les ajouts sont
   additifs.
6. Ouvrir une branche depuis `upstream/main` et une PR vers `Anwar77-b:main`.
