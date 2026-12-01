# Journal des modifications

Format inspiré de [Keep a Changelog](https://keepachangelog.com/fr/1.1.0/).
Les références `#N` renvoient aux pull requests du dépôt de base
`Anwar77-b/Employee_Attrition-Prediction-with-data-mining`.

---

## [Unreleased]

### Ajouté

- `docs/TRACABILITE.md` : registre des pull requests, convention de commits et
  rattachement des commits directs antérieurs.
- `docs/CHANGELOG.md` : présent journal des modifications.
- `.github/PULL_REQUEST_TEMPLATE.md` : checklist de revue (contrats ML, tests,
  absence de suppression, anonymat).

### Modifié

- `docs/PLAN_PROJET.md` : matrice de traçabilité actualisée avec les PR #16 à #19
  et écart de notation courant.
- `README.md` : liens vers la traçabilité et le journal des modifications.

---

## [1.0.0] - 2026-11-30

Référence : `dbcddc50ae6cc21ab564bfe061fa41af2aac855b`.

### Ajouté

- **Technical ML Core** (#18) : règles d'association déterministes
  (`src/association_rules.py`), surveillance PSI/KS (`src/drift.py`), distance de
  Minkowski (`p = 3`) dans les grilles K-NN, export lisible des hyperparamètres
  (`docs/best_hyperparameters.json`), tests dédiés.
- **Application & UI** (#19) : écrans « Règles d'association » et « Surveillance
  du drift », guide de déploiement (`docs/DEPLOIEMENT.md`), captures d'écran
  (`docs/captures/`), tests de contrat des nouveaux résultats.
- **Console RH** (#17) : console Streamlit de huit écrans, thème centralisé
  (`app/theme.py`), guide utilisateur (`docs/INTERFACE.md`).
- **Rapport scientifique** (#14) : source Markdown
  (`docs/rapport/rapport.md`) et PDF reproductible
  (`docs/Rapport_MiniProject.pdf`, alias `docs/Rapport_Projet.pdf`).
- **Modèles et explicabilité** (#13) : modèles d'ensemble, K-NN cosinus,
  `SelectKBest` dans le Pipeline, explicabilité SHAP locale.
- **Clustering avancé** (#12) : K-Medoids, DIANA, dendrogramme, indices de
  validation, K-Means en géométrie cosinus.
- **Outliers** (#11) : Z-score, IQR, Isolation Forest et LOF.
- **Organisation et métriques** (#9, #10) : plan de projet, conventions,
  clarification des métriques.

### Modifié

- **Audit** (#16) : bundle `{model, threshold}` sécurisé, interface alignée sur
  les contrats, documentation corrigée.
- **Pipeline du guide** : six clés historiques conservées (`ZeroR`, `KNN`,
  `DecisionTree`, `RandomForest`, `NaiveBayes`, `SVM`), seuil de décision `0,5`
  dans le bundle applicatif.
- **Documentation** : README, dictionnaire de données, guide d'implémentation,
  métriques et inventaire des résultats réconciliés.

### Corrigé

- Chargement des anciens artefacts `Pipeline` nus normalisé en bundle par
  `src.models.load_bundle`.
- Imports du pipeline du guide réparés après le refactoring de
  `src/preprocessing.py`.
- Jeu de test réservé à l'évaluation finale ; préprocesseur ajusté dans chaque
  pli de validation croisée.

### Tests

- `pytest tests -q` : 93 tests verts sur `dbcddc5`.
- Couverture : prétraitement, contrats de données, modèles étendus,
  explicabilité, outliers, clustering, association, drift, Minkowski, interface.

---

## Historique antérieur (synthèse)

| Date | Jalon | PR |
|---|---|---|
| 2026-10-03 | Initialisation du dépôt | — |
| 2026-11-04 | Premier apport du fork | #1 |
| 2026-11-09 | Dictionnaire de données et audit | #3 |
| 2026-11-19 | Pipeline supervisé et modèles non supervisés | #4, #5 |
| 2026-11-21 | Tests complets et artefacts ignorés | #6, #7 |
| 2026-11-23 | Documentation et mapping CRISP-DM | #8 |
| 2026-11-24 | Plan de projet, métriques, outliers | #9, #10, #11 |
| 2026-11-25 | Clustering avancé | #12 |
| 2026-11-26 | Modèles explicables, rapport, interface, audit | #13, #14, #15, #16 |
| 2026-11-27 | Console RH huit écrans | #17 |
| 2026-11-30 | Technical ML Core et UI dix écrans | #18, #19 |

Les commits directs antérieurs à la convention (messages `v2`, `virefication`,
`rapport`, …) sont rattachés à leur contenu dans
[`docs/TRACABILITE.md`](TRACABILITE.md#5-commits-directs-antérieurs-à-la-convention).
