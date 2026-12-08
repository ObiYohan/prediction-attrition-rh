# prediction-attrition-rh

Prédiction des démissions d'employés à partir de données RH (classification binaire).

## Objectif

Identifier les employés à risque de quitter l'entreprise et comprendre les facteurs qui expliquent ces départs. Le modèle privilégie le **recall** : mieux vaut une fausse alerte qu'une démission non détectée.

## Données

Trois extraits CSV (1 470 employés, sans valeurs manquantes) dans [data_source/](data_source/) :

- `extrait_sirh.csv` : informations RH (âge, poste, revenu, ancienneté…)
- `extrait_sondage.csv` : sondage employés, dont la cible `a_quitte_l_entreprise`
- `extrait_eval.csv` : évaluations et satisfaction

La classe cible est déséquilibrée (~17 % de démissions).

## Démarche

1. Analyse exploratoire, nettoyage et jointure des sources
2. Feature engineering (catégories d'âge et de revenu, score de satisfaction moyen)
3. Modèle de référence (Dummy), puis Régression logistique, Random Forest et XGBoost
4. Rééquilibrage des classes avec SMOTE
5. Optimisation des hyperparamètres (Optuna) et du seuil de décision
6. Interprétation du modèle avec SHAP

Tout le travail est dans le notebook [Projet4.ipynb](Projet4.ipynb).

## Installation

Python 3.14 et [uv](https://docs.astral.sh/uv/) :

```bash
uv sync
uv run --with jupyter jupyter notebook Projet4.ipynb
```

## Stack

pandas, scikit-learn, imbalanced-learn, XGBoost, Optuna, SHAP, matplotlib, seaborn
