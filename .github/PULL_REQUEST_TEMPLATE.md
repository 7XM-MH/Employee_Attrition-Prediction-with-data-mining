# Description

<!-- Résumé court du lot et de l'objectif métier ou technique. -->

## Type de changement

- [ ] `feat` — nouvelle fonctionnalité ou nouveau module
- [ ] `fix` — correction de comportement
- [ ] `docs` — documentation seule
- [ ] `test` — tests seuls
- [ ] `chore` — outillage ou configuration

## Traçabilité

| Élément | Valeur |
|---|---|
| Lot / sujet | |
| Base (`upstream/main`) | |
| Branche | |
| PR liée | |

## Checklist — contrats ML

- [ ] `No -> 0` et `Yes -> 1` inchangés.
- [ ] Exactement 12 variables explicatives.
- [ ] `EmployeeID` et `Attrition` exclus de `X`.
- [ ] Un seul `Pipeline` scikit-learn par modèle.
- [ ] Probabilité de la classe `Yes` renvoyée par `predict_proba`.
- [ ] Six clés conservées : `ZeroR`, `KNN`, `DecisionTree`, `RandomForest`,
      `NaiveBayes`, `SVM`.
- [ ] Bundle `{model, threshold}` chargeable, seuil applicatif `0,5`.

## Checklist — qualité

- [ ] Aucun fichier existant supprimé ou renommé.
- [ ] Aucun PDF binaire modifié sans régénération reproductible.
- [ ] Aucun nom, prénom, e-mail, matricule ou jeton dans les fichiers modifiés.
- [ ] Les liens Markdown internes ajoutés sont valides.
- [ ] `git diff --diff-filter=D --name-only upstream/main...HEAD` est vide.

## Validation exécutée

```text
python -m pytest tests -q
python -m compileall -q src scripts app tests
git diff --check
```

| Commande | Résultat réel |
|---|---|
| `pytest` | |
| `compileall` | |
| `git diff --check` | |

## Notes pour la revue

<!-- Points d'attention, limites connues, artefacts non versionnés. -->

---

> L'auteur ne merge pas sa propre PR. Le merge est réalisé par le propriétaire
> du dépôt de base après revue.
