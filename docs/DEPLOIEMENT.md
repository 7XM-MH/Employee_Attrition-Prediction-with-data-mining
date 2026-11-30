# Déploiement de la console Attrition RH

> [!WARNING]
> Application **académique** fondée sur un jeu **synthétique**. Les scores et les
> règles affichés ne doivent jamais fonder une décision RH réelle.

Cette page décrit le lancement local reproductible de la console Streamlit, les
dix écrans disponibles et les preuves visuelles des deux écrans ajoutés
« Règles d'association » et « Surveillance du drift ».

---

## 1. Prérequis et lancement

Depuis la racine du dépôt :

```bash
python -m venv venv
venv\Scripts\activate          # Linux/macOS : source venv/bin/activate
python -m pip install -r requirements.txt
python -m streamlit run app/Home.py
```

Streamlit ouvre par défaut l'adresse `http://localhost:8501`. Si le port est déjà
occupé, utiliser le port `8502` :

```bash
python -m streamlit run app/Home.py --server.port 8502
```

La configuration visuelle de l'application se trouve dans
`.streamlit/config.toml` ; la charte et les composants partagés sont dans
`app/theme.py` et `app/utils.py`.

### Vérification rapide

```bash
# État du serveur Streamlit
curl http://localhost:8501/_stcore/health
```

Les deux nouveaux écrans sont accessibles directement :

- `http://localhost:8501/Regles_Association`
- `http://localhost:8501/Surveillance_Drift`

---

## 2. Les dix écrans

| # | Écran | Fichier | Rôle |
|---|---|---|---|
| 1 | Accueil | `app/Home.py` | KPI globaux et navigation vers les neuf autres écrans. |
| 2 | Qualité & outliers | `app/pages/0_Qualite_Donnees.py` | Manquants, doublons, plages et rapport outliers. |
| 3 | Exploration RH | `app/pages/1_Dashboard.py` | Filtres, distributions, corrélations et tests statistiques. |
| 4 | Prédiction individuelle | `app/pages/2_Prediction.py` | Formulaire des 12 variables, score et recommandations. |
| 5 | Performance modèles | `app/pages/3_Performance_Modeles.py` | Comparaison des six modèles, CV, ROC/PR et confusions. |
| 6 | Facteurs de démission | `app/pages/4_Facteurs_Demission.py` | Importance des variables et explications SHAP. |
| 7 | Prédiction en lot | `app/pages/5_Prediction_en_lot.py` | Trame CSV, import, contrôle du schéma et export. |
| 8 | À propos | `app/pages/6_A_Propos.py` | Démarche, dictionnaire, contrat modèle et éthique. |
| 9 | Règles d'association | `app/pages/7_Regles_Association.py` | Support, confiance, lift, filtres et top règles. |
| 10 | Surveillance du drift | `app/pages/8_Surveillance_Drift.py` | PSI, KS, seuils, effectifs, moyennes et badges d'état. |

Les écrans 9 et 10 lisent uniquement des artefacts versionnés :

- `results/association_rules.csv` et `reports/figures/43_association_rules.png` ;
- `results/drift_report.csv` et `reports/figures/44_drift_probabilities.png`.

Aucun de ces écrans ne réentraîne un modèle ni ne recalcule les métriques. La
logique de production reste dans `src/association_rules.py` et `src/drift.py`.

---

## 3. Preuves visuelles

Les captures suivantes ont été réalisées en lançant réellement l'application
locale sur le jeu synthétique, sans donnée personnelle réelle.

### Écran 9 — Règles d'association

![Écran Règles d'association avec KPI, filtres, tableau et top règles par lift](captures/07_regles_association.png)

### Écran 10 — Surveillance du drift

![Écran Surveillance du drift avec badges PSI/KS, KPI, figure et rapport détaillé](captures/08_surveillance_drift.png)

Les captures ne contiennent que des libellés de variables, des métriques
agrégées et des identifiants de modalités synthétiques (`JobLevel=4`,
`MonthlyIncome=Q4`, etc.). Aucun nom, prénom, e-mail, matricule ou jeton n'est
affiché.

---

## 4. Démonstration et hébergement

Il n'existe pas de lien public Streamlit Community Cloud versionné pour cette
livraison. La démonstration est **locale et reproductible** avec les commandes
du §1.

Pour une publication ultérieure sur Streamlit Community Cloud, le point d'entrée
à déclarer est `app/Home.py` et les dépendances sont déjà listées dans
`requirements.txt`. Aucun secret ne doit être ajouté au dépôt : les artefacts
sont versionnés ou régénérés par les scripts.

---

## 5. Régénération des artefacts

```bash
python scripts/run_association_rules.py   # results/association_rules.csv + figure 43
python scripts/train_pipeline.py          # bundle nécessaire au calcul du drift
python scripts/monitor_drift.py           # results/drift_report.csv + figure 44
```

En cas d'absence d'un CSV, les écrans 9 et 10 affichent un avertissement
explicite avec la commande de régénération. Ils ne fabriquent aucune valeur.

---

## 6. Contrôles avant mise à disposition

```bash
pytest -q
python -m compileall -q src scripts app tests
git diff --check
```

Les contrôles ML restent inchangés : `No → 0`, `Yes → 1`, douze variables
explicatives, `EmployeeID` et `Attrition` exclus de `X`, six clés de modèles et
seuil de décision `0,5` dans le bundle applicatif.

---

## 7. Avertissement académique

Cette console est un support pédagogique de Data Mining. Elle illustre des
techniques de classification, de recherche d'associations et de surveillance de
dérive sur des données fictives. Elle ne constitue ni un outil de gestion RH, ni
une recommandation de licenciement, de promotion ou de sanction.
