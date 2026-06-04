# 🏠 End-to-End Boston Housing Valuation Engine

[![Python](https://img.shields.io/badge/Python-3.9%2B-blue.svg)](https://www.python.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-v0.100%2B-009688.svg)](https://fastapi.tiangolo.com)
[![Streamlit](https://img.shields.io/badge/Streamlit-v1.25%2B-FF4B4B.svg)](https://streamlit.io)
[![Optuna](https://img.shields.io/badge/Optuna-Optimized-teal.svg)](https://optuna.org)

Ce dépôt héberge un écosystème complet de prédiction immobilière industrielle basé sur le dataset historique de Boston. Ce projet démontre l'intégration d'un pipeline complet allant du nettoyage clinique des données et du feature engineering avancé jusqu'au déploiement sous forme d'architecture microservices (API REST + Dashboard Utilisateur).

---

## 🏗️ Architecture Globale de l'Écosystème

L'application est découpée en deux briques logicielles indépendantes qui communiquent via des requêtes HTTP asynchrones, garantissant une séparation stricte des responsabilités (SOC) :


[ Streamlit Web App ]  (Interface Utilisateur)
           │
           ▼  (Requête HTTP POST / Payload JSON)
    [ FastAPI REST ]     (Moteur d'Inférence & Pare-feu Pydantic)
           │
           ▼  (Inférence en mémoire basse latence)
 [ ElasticNet Pipeline ] (Scikit-Learn .pkl)


---

## 🛠️ Approche Scientifique & Techniques Clés

L'approche se distingue par un raffinement progressif de la performance, guidé par l'intuition métier plutôt que par la simple force brute algorithmatique.

### 1. Nettoyage Clinique des Données & Alignement
* **Traitement des Outliers :** Élimination chirurgicale des anomalies sur la variable `LSTAT` via la méthode de l'Écart Interquartile (IQR).
* **Neutralisation des Biais :** Plafonnement de la cible `MEDV` à la moustache supérieure pour corriger l'effet d'écrêtage artificiel des propriétés à 50k$ qui induisait le modèle en erreur.

### 2. Feature Engineering Hybride (Humain + Machine)
* **Redressement de Distribution :** Application d'une transformation logarithmique (`np.log1p`) sur la variable `CRIM` afin de normaliser sa distribution hautement asymétrique.
* **Incrustation d'Interactions Métiers :** Conception de variables combinées stratégiques traduisant des dynamiques urbaines réelles :
  * `CRIM_CHAS` : Captation de la prime d'attractivité fluviale face à la criminalité.
  * `RM_CRIM_LOG` & `RM_INDUS_NOX_INT` : Évaluation de la dépréciation des grands espaces par la criminalité locale ou l'exposition industrielle polluante.
  * `INDUS_PTRATIO_LSTAT` : Modélisation du "cocktail toxique" de dépréciation (zones industrielles, écoles surchargées, indicateurs de bas revenus).

### 3. Pipeline Industriel & Optimisation Bayésienne
* **Zéro Data Leakage :** Encapsulation stricte des étapes de transformation géométrique (`PolynomialFeatures`) et de mise à l'échelle (`StandardScaler`) au sein d'un composant `Pipeline` Scikit-Learn.
* **Hyper-tuning par Optuna :** Lancement d'une étude d'optimisation bayésienne sur 50 simulations avec validation croisée (5-Fold CV) pour ajuster dynamiquement le degré polynomial ainsi que la force de régularisation et le ratio L1/L2 du modèle **ElasticNet**.

---

## 📊 Résultats & Analyse Métier

Le diagnostic final du modèle valide la robustesse scientifique de l'algorithme avant sa mise en production.

### Métriques de Performance Principales
* **RMSE (Marge d'erreur moyenne) :** Le modèle capture désormais la réalité du marché avec une déviation résiduelle minimale en milliers de dollars.
* **R² Score (Variance expliquée) :** Le Feature Engineering hybride a permis un bond de performance spectaculaire, expliquant la majeure partie de la variance du prix des logements qui a conduit à R² Score de 0.8491%.

### Interprétation Graphique des Résidus & Coefficients
1. **Linéarité Réel vs Prédit :** Le resserrement du nuage de points le long de la diagonale idéale confirme la suppression du flou prédictif intermédiaire et l'impact positif du nettoyage des outliers.
2. **Homoscédasticité Validée :** La distribution des erreurs forme une magnifique distribution normale (courbe en cloche) centrée sur zéro, prouvant l'absence de biais systématique.
3. **Facteurs Décisifs :** L'IA confirme la nature non linéaire de la valeur de l'espace (`RM^2` positif exponentiel) tout en identifiant précisément les facteurs de destruction fiscale ou logistique de la valeur (coefficients négatifs).

---

## 🚀 Guide de Démarrage Rapide

### 1. Installation des Dépendances
```bash
pip install fastapi uvicorn streamlit requests numpy pandas scikit-learn optuna joblib matplotlib seaborn



















