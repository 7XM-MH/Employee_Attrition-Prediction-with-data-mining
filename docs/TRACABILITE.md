# Traçabilité Git et registre des pull requests

Ce document retrace l'historique réel du dépôt : branches, pull requests,
commits de merge et livrables associés. Il complète [`docs/PLAN_PROJET.md`](PLAN_PROJET.md)
et [`docs/CHANGELOG.md`](CHANGELOG.md).

> [!NOTE]
> L'historique antérieur à la convention de contribution (novembre 2026) contient
> des commits directs aux messages courts (`v2`, `virefication`, `rapport`, …).
> Ils sont conservés tels quels pour ne pas réécrire l'historique public ; la
> section 5 les rattache à leur lot et à leurs fichiers.

---

## 1. Dépôt de référence

| Élément | Valeur |
|---|---|
| Dépôt de base | `https://github.com/Anwar77-b/Employee_Attrition-Prediction-with-data-mining` |
| Branche protégée | `main` |
| Dernier commit d'intégration documenté | `dbcddc50ae6cc21ab564bfe061fa41af2aac855b` |
| Date du dernier merge documenté | 2026-11-30 |
| Remote de travail recommandé | `upstream` = dépôt de base, `origin` = fork personnel |
| Commande de vérification du SHA | `git rev-parse HEAD` |

Toute évaluation doit citer un SHA complet. Le SHA court (`git rev-parse --short HEAD`)
suffit pour la lecture, mais le SHA complet est la seule référence non ambiguë.

---

## 2. Modèle de branches

- `main` est la branche d'intégration ; elle n'est jamais modifiée directement.
- Chaque lot ou correction part d'un fork personnel, depuis `upstream/main` à jour :

  ```bash
  git fetch upstream --prune
  git switch -c feature/<sujet-court> --track upstream/main
  ```

- Une branche porte un seul sujet et une seule pull request.
- La PR cible toujours `Anwar77-b:main`. L'auteur ne merge pas sa propre PR.
- Les branches de fork obsolètes ne servent jamais de base : elles produisent des
  suppressions apparentes massives dans le diff.

---

## 3. Convention de commits

Format : `<type>: <description impérative courte>`, en minuscules, sans point final.

| Type | Usage |
|---|---|
| `feat:` | nouvelle fonctionnalité ou nouveau module |
| `fix:` | correction de comportement |
| `docs:` | documentation seule |
| `test:` | ajout ou correction de tests |
| `chore:` | outillage, configuration, nettoyage |

Les commits de merge générés par GitHub conservent le format
`Merge pull request #N from <fork>/<branche>`. Les commits antérieurs à la
convention sont documentés au §5 plutôt que réécrits.

---

## 4. Registre des pull requests

`head` désigne le dernier commit de la branche avant merge ; `merge` désigne le
commit d'intégration dans `main`.

| PR | Date | Auteur | Branche | head | merge | Objet |
|---:|---|---|---|---|---|---|
| #1 | 2026-11-04 | 7XM-MH | `main` | `03beb15` | `3fc8439` | premier apport du fork |
| #2 | — | 7XM-MH | `feature/data-audit` | `d52d0c8` | — | fermée sans merge (doublon de #3) |
| #3 | 2026-11-09 | 7XM-MH | `docs/data-dictionary` | `c08fdb4` | `02de0fb` | dictionnaire de données et audit |
| #4 | 2026-11-19 | 7XM-MH | `feature/lot1-entrainement` | `0eca8f4` | `1750cef` | pipeline supervisé conforme au guide |
| #5 | 2026-11-19 | 7XM-MH | `feature/lot2-unsupervised` | `d9be5b9` | `b469413` | KMeans, PCA, agglomératif, DBSCAN |
| #6 | 2026-11-21 | 7XM-MH | `feature/lot2-gitignore` | `3e6528f` | `5c0092e` | artefacts générés ignorés |
| #7 | 2026-11-21 | 7XM-MH | `feature/lot3-tests` | `a82990b` | `1f4ee04` | suite de tests complète |
| #8 | 2026-11-23 | 7XM-MH | `feature/lot4-documentation` | `b64a064` | `831b988` | documentation et mapping CRISP-DM |
| #9 | 2026-11-24 | mustazaidi1234-ops | `feature/lot0-organisation` | `013dc27` | `cc89bae` | organisation et plan de projet |
| #10 | 2026-11-24 | mustazaidi1234-ops | `feature/lot1-metriques-guide` | `ae382e2` | `029f069` | métriques et guide cohérents |
| #11 | 2026-11-24 | Venom-yk | `feature/lot2-outliers-avances` | `785120c` | `cccaf3a` | détection avancée des outliers |
| #12 | 2026-11-25 | HABIBMohamed-0329 | `feature/lot3-clustering-avance` | `0baf051` | `8083ed3` | K-Medoids, DIANA, dendrogramme |
| #13 | 2026-11-26 | 7XM-MH | `feature/lot4-modeles-explicabilite` | `654ebfb` | `a2d6971` | modèles d'ensemble et SHAP |
| #14 | 2026-11-26 | 7XM-MH | `feature/lot5-rapport-scientifique` | `f7a336b` | `8e757c3` | rapport scientifique PDF |
| #15 | 2026-11-26 | 7XM-MH | `feature/lot6-interface-streamlit` | `76c195c` | `85070e2` | interface alignée sur les contrats |
| #16 | 2026-11-26 | 7XM-MH | `feature/audit-correctifs` | `1dcc33a` | `58a7847` | audit bundle, interface et documentation |
| #17 | 2026-11-27 | Venom-yk | `feature/gui-console-attrition` | `9d78456` | `22427b8` | console RH, 8 écrans |
| #18 | 2026-11-30 | Venom-yk | `feature/technical-ml-core` | `752c6da` | `50b9cb5` | association, drift, Minkowski |
| #19 | 2026-11-30 | HABIBMohamed-0329 | `feature/ui-association-drift` | `0c77ea9` | `dbcddc5` | écrans association et drift |

Contrôle de cohérence : chaque `merge` de la colonne précédente doit être un
ancêtre de `main` :

```bash
git merge-base --is-ancestor <merge> upstream/main && echo OK
```

---

## 5. Commits directs antérieurs à la convention

Ces commits sont antérieurs à la règle « une branche, une PR ». Ils restent dans
l'historique ; le tableau les rattache à leur contenu réel.

| Commit | Date | Message | Contenu principal | Rattaché à |
|---|---|---|---|---|
| `5325e67` | 2026-10-03 | `init the project structure` | socle du dépôt | amorçage |
| `ac81275`–`190a495` | 2026-11-06 | `commit`, `commit 2`, `Add notes.txt` | `.gitignore`, `requirements.txt`, notes | amorçage |
| `263719e` | 2026-11-06 | `Application web` | README et squelettes Streamlit | interface initiale |
| `2642f11` | 2026-11-08 | `feat: Implement complete training pipeline…` | `DISCOVERY.md`, pages Streamlit, guide | lot entraînement |
| `5de234f` | 2026-11-11 | `feat(ui): Amelioration du design…` | thème et composants Streamlit | interface |
| `d03f51b` | 2026-11-12 | `feat(eda): Add EDA & Cleaning page…` | page EDA, `clean_data()` | données / interface |
| `f6aa2b4` | 2026-11-18 | ajout d'artefacts | `data/processed`, `models`, tests | lot entraînement |
| `1bc2e4e` | 2026-11-21 | `dummy` | ajout accidentel d'un fichier Access | nettoyage |
| `6cd7495` | 2026-11-21 | `"preprocessing"` | notebooks 02/03, `src/preprocessing.py`, tests | préparation |
| `be14652` | 2026-11-21 | `EDA et tests` | notebook 01, figures 01 à 08 | exploration |
| `c100992` | 2026-11-22 | `Modèles` | notebook 03, figures 09 à 16 | modélisation |
| `786cb80` | 2026-11-22 | `Optimization` | notebook 04, cache de recherche, figures 24+ | optimisation |
| `ee04849` | 2026-11-22 | `DELETE` | suppression du notebook obsolète `02_statistical_analysis` | nettoyage |
| `15b1558` | 2026-11-24 | `rapport` | ajout du modèle PDF dans `reports/` | documentation |
| `7a5295e` | 2026-11-24 | `rapport` | déplacement du modèle PDF vers `docs/` | documentation |
| `9233737` | 2026-11-24 | `Refactor code structure…` | `app/style.css`, `src/models.py`, rapport | interface / modèles |
| `33a8b37` | 2026-11-26 | `virefication` | notebook 05, figure 35, `test.py` | évaluation |
| `930222a` | 2026-11-26 | `v2` | notebooks 01 à 04, cache de recherche | évaluation |

Depuis la PR #9, chaque livraison passe par une branche et une PR distinctes.

---

## 6. Versions et tags

| Version | Référence | Contenu |
|---|---|---|
| `v1.0.0` (recommandée) | `dbcddc5` | technical ML core, UI 10 écrans, rapport et tests |

La création d'un tag annoté relève du propriétaire du dépôt de base :

```bash
git tag -a v1.0.0 dbcddc5 -m "Livraison académique 2026/2027"
git push upstream v1.0.0
```

Aucun tag n'est créé par une pull request : les tags ne font pas partie du diff.

---

## 7. Commandes d'audit

```bash
# État du dépôt et SHA évalué
git rev-parse HEAD
git log --first-parent --format='%h %ad %s' --date=short -20

# Ancêtre d'un commit de merge
git merge-base --is-ancestor <merge> upstream/main && echo OK

# Fichiers d'une PR
git diff --name-status <base>..<head>

# Absence de suppression dans la branche courante
git diff --diff-filter=D --name-only upstream/main...HEAD

# Validation locale
python -m pytest tests -q
python -m compileall -q src scripts app tests
git diff --check
```

---

## 8. Anonymat

Les identifiants GitHub figurent uniquement dans ce registre pour la traçabilité
des commits. Aucun nom, prénom, adresse électronique ou matricule n'est enregistré
dans les fichiers du dépôt, les messages de commit ou les comptes rendus.
