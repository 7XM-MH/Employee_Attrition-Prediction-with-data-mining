# Grille d'évaluation — critère → preuve

Ce document relie chaque critère de la grille d'évaluation du mini-projet à une
preuve vérifiable dans le dépôt. Il sert de guide de correction : chaque ligne
indique où lire le travail et quelle commande le reproduit.

> [!NOTE]
> Les notes ci-dessous sont celles de l'évaluation reçue sur le commit
> `22427b8b` (28 novembre 2026). Elles ne constituent pas une auto-évaluation :
> elles servent à situer les preuves produites depuis.

---

## 1. Technical ML Core — 8,172 / 10

| Critère | Preuve dans le dépôt | Fichier / commande |
|---|---|---|
| Pipeline end-to-end | Prétraitement → entraînement → évaluation → explicabilité → rapport | `scripts/run_preprocessing.py` → `scripts/train_pipeline.py` → `scripts/generate_rapport.py` |
| Prévention des fuites | Un seul `Pipeline` (préprocesseur + classifieur) ajusté dans chaque pli | `src/preprocessing.py`, `src/models.py`, `tests/test_models.py` |
| Contrats de données | `No -> 0`, `Yes -> 1`, 12 features, `EmployeeID`/`Attrition` exclus | `tests/test_data_contract.py`, `tests/test_audit_corrections.py` |
| Modèles supervisés | 14 configurations définies, 9 variantes évaluées, six clés du guide | `src/models.py`, `results/model_comparison.csv` |
| Métriques et seuil | AP, ROC-AUC, F1, IC bootstrap, seuil optimisé | `results/metrics_bootstrap_ic.csv`, `src/evaluation.py` |
| Outliers | IQR, Z-score, Isolation Forest, LOF | `src/outliers.py`, `results/outliers_report.csv`, figure 36 |
| Non supervisé | KMeans, PCA, agglomératif, DBSCAN, K-Medoids, DIANA, cosinus | `src/unsupervised.py`, `results/clustering_advanced.csv`, figures 37–41 |
| Explicabilité | SHAP local, top 3 facteurs, refus de la cible et de l'identifiant | `src/explainability.py`, `results/explainability_top3.csv`, figure 42 |
| Règles d'association | 100 règles déterministes support/confiance/lift | `src/association_rules.py`, `results/association_rules.csv`, figure 43 |
| Dérive | PSI et test KS sur les probabilités `Yes` | `src/drift.py`, `results/drift_report.csv`, figure 44 |
| Distances | Euclidienne, Manhattan, Minkowski (`p = 3`), cosinus | `scripts/compare_minkowski.py`, `results/minkowski_comparison.csv` |
| Tests | 93 tests verts sur `dbcddc5` | `python -m pytest tests -q` |

Détail méthodologique : [`docs/METRIQUES.md`](METRIQUES.md),
[`docs/OUTLIERS.md`](OUTLIERS.md), [`docs/CLUSTERING_AVANCE.md`](CLUSTERING_AVANCE.md),
[`docs/ASSOCIATION_DRIFT.md`](ASSOCIATION_DRIFT.md).

---

## 2. Application & UI — 2,814 / 4

| Critère | Preuve dans le dépôt | Fichier / commande |
|---|---|---|
| Application web fonctionnelle | Console Streamlit de dix écrans | `python -m streamlit run app/Home.py` |
| Chargement du modèle | Bundle `{model, threshold}` via `src.models.load_bundle` | `app/Home.py`, `app/utils.py` |
| Prédiction individuelle | Formulaire sur les 12 variables, probabilité `Yes` | `app/pages/2_Prediction.py` |
| Prédiction en lot | Import CSV, validation du schéma, export | `app/pages/5_Prediction_en_lot.py` |
| Explicabilité dans l'UI | Facteurs de démission SHAP | `app/pages/4_Facteurs_Demission.py` |
| Règles d'association | Écran filtrable, top lift | `app/pages/7_Regles_Association.py` |
| Surveillance du drift | Badges PSI/KS, distributions | `app/pages/8_Surveillance_Drift.py` |
| Tests d'interface | Smoke tests des pages et contrats de résultats | `tests/test_app_smoke.py` |
| Preuves visuelles | Captures des écrans | `docs/captures/01_*.png` à `08_*.png` |
| Guide utilisateur et déploiement | Lancement, schéma CSV, limites | [`docs/INTERFACE.md`](INTERFACE.md), [`docs/DEPLOIEMENT.md`](DEPLOIEMENT.md) |

---

## 3. Git Traceability — 2,313 / 3

| Critère | Preuve dans le dépôt | Fichier / commande |
|---|---|---|
| Branche par lot | Une branche `feature/*` par livraison | `git branch -r` |
| Pull request par lot | PR #1 à #19 vers `Anwar77-b:main` | `docs/TRACABILITE.md` §4 |
| SHA de tête et de merge | Colonnes `head` et `merge` du registre | `docs/TRACABILITE.md` §4 |
| Commits de merge ancêtres de `main` | Contrôle `git merge-base --is-ancestor` | `docs/TRACABILITE.md` §4 |
| Convention de commits | `<type>: <description>` | [`CONTRIBUTING.md`](../CONTRIBUTING.md), `docs/TRACABILITE.md` §3 |
| Commits historiques rattachés | Tableau des commits directs | `docs/TRACABILITE.md` §5 |
| Journal des versions | Format Keep a Changelog | `docs/CHANGELOG.md` |
| Modèle de revue | Checklist ML, tests, anonymat | `.github/PULL_REQUEST_TEMPLATE.md` |
| Plan et matrice | Lots → branches → PR → fichiers | [`docs/PLAN_PROJET.md`](PLAN_PROJET.md) §7 |

---

## 4. Documentation — 2,213 / 3

| Critère | Preuve dans le dépôt | Fichier / commande |
|---|---|---|
| Rapport scientifique | Source Markdown et PDF reproductible | [`docs/rapport/rapport.md`](rapport/rapport.md), `python scripts/generate_rapport.py` |
| Structure académique | Résumé, problématique, données, méthodes, résultats, limites, conclusion | `docs/rapport/rapport.md` §1 à §15 |
| Résultats chiffrés | Métriques réelles issues des CSV versionnés | `results/*.csv`, rapport §6 à §11 |
| Architecture | Flux de données, rôles des dossiers, contrats | [`docs/ARCHITECTURE.md`](ARCHITECTURE.md) |
| README | Vue d'ensemble, démarrage, mapping CRISP-DM, tableau des livrables | [`README.md`](../README.md) |
| Documentation par brique | Métriques, outliers, clustering, association/dérive, interface | `docs/METRIQUES.md`, `docs/OUTLIERS.md`, `docs/CLUSTERING_AVANCE.md`, `docs/ASSOCIATION_DRIFT.md`, `docs/INTERFACE.md` |
| Traçabilité documentaire | Registre et changelog | `docs/TRACABILITE.md`, `docs/CHANGELOG.md` |
| Reproductibilité | Commandes et artefacts générés | Rapport §13, [`README.md`](../README.md) §8 |
| Anonymat | Aucun nom, e-mail, matricule ou jeton dans les fichiers suivis | [`README.md`](../README.md) §10 |

---

## 5. Reproduire les preuves

Depuis la racine du dépôt :

```bash
python scripts/train_pipeline.py          # bundle applicatif au seuil 0,5
python scripts/run_outliers.py
python scripts/run_unsupervised_advanced.py
python scripts/run_explainability.py
python scripts/run_association_rules.py
python scripts/monitor_drift.py
python scripts/compare_minkowski.py
python scripts/generate_rapport.py        # régénère les PDF
python -m pytest tests -q                 # 93 tests
```

Contrôles de traçabilité :

```bash
git rev-parse HEAD
git log --first-parent --format='%h %ad %s' --date=short -20
git diff --diff-filter=D --name-only upstream/main...HEAD   # doit être vide
```

---

> [!WARNING]
> Projet **académique** sur données synthétiques. Aucune sortie de ce dépôt ne
> doit fonder une décision RH réelle.
