import streamlit as st
import requests
import pandas as pd
import matplotlib.pyplot as plt
import numpy as np

# Configurer la page en premier lieu
st.set_page_config(
    page_title="Boston Housing Estimator",
    page_icon="🏠",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Empêcher Matplotlib d'utiliser l'interface graphique système (très important pour Streamlit)
import matplotlib
matplotlib.use('Agg')

API_URL = "http://localhost:8000/predict"

# Initialisation de l'historique
if "predictions_history" not in st.session_state:
    st.session_state.predictions_history = []

# Barre latérale
st.sidebar.title("🗂️ Navigation")
mode = st.sidebar.radio("Sélectionnez un mode :", ["Prédiction Unique", "Import Dataset", "Historique & Export"])

# =====================================================================
# MODE 1 : PRÉDICTION UNIQUE
# =====================================================================
if mode == "Prédiction Unique":
    st.title("🏠 Boston Housing Price Estimator")
    st.markdown("""
        Cette application utilise un modèle **ElasticNet optimisé via Optuna** pour estimer la valeur médiane d'un bien immobilier.
        Remplissez les caractéristiques du quartier ci-dessous pour obtenir une prédiction instantanée.
    """)
    st.write("---")

    st.subheader("📊 Caractéristiques du Bien et de l'Environnement")
    
    # Utilisation de clés strictes sur les widgets pour éviter que Streamlit ne perde ses nœuds HTML
    col1, col2, col3 = st.columns(3)
    with col1:
        st.markdown("### 🏘️ Propriété")
        RM = st.number_input("Nombre moyen de pièces (RM)", min_value=1.0, max_value=15.0, value=6.5, step=0.1, key="p_rm")
        AGE = st.slider("Proportion de logements construits avant 1940 (%)", min_value=0.0, max_value=100.0, value=65.0, key="p_age")
        CHAS = st.selectbox("Borde le fleuve Charles ? (CHAS)", options=[0, 1], format_func=lambda x: "Oui" if x == 1 else "Non", key="p_chas")
    
    with col2:
        st.markdown("### 📍 Quartier & Économie")
        LSTAT = st.slider("Pourcentage de statut social bas (LSTAT)", min_value=0.0, max_value=100.0, value=12.0, key="p_lstat")
        CRIM = st.number_input("Taux de criminalité par habitant (CRIM)", min_value=0.0, max_value=100.0, value=0.3, step=0.01, key="p_crim")
        PTRATIO = st.number_input("Ratio élèves-enseignant (PTRATIO)", min_value=1.0, max_value=30.0, value=18.0, step=0.1, key="p_ptratio")
        TAX = st.number_input("Taux de taxe foncière (TAX pour 10k$)", min_value=100.0, max_value=800.0, value=400.0, step=10.0, key="p_tax")
    
    with col3:
        st.markdown("### 🏗️ Urbanisme & Logistique")
        INDUS = st.slider("Proportion de zones industrielles (%) (INDUS)", min_value=0.0, max_value=100.0, value=11.0, key="p_indus")
        NOX = st.slider("Concentration de polluants (NOX en ppm)", min_value=0.3, max_value=1.0, value=0.55, step=0.01, key="p_nox")
        DIS = st.number_input("Distance aux centres d'emploi (DIS)", min_value=1.0, max_value=15.0, value=3.8, step=0.1, key="p_dis")
        ZN = st.number_input("Proportion de grands terrains résidentiels (%) (ZN)", min_value=0.0, max_value=100.0, value=11.0, key="p_zn")
        B = 356.6
    
    st.write("---")
    
    # Zone d'affichage isolée pour les résultats du calcul
    output_zone = st.container()

    if st.button("🚀 Calculer l'estimation du bien", type="primary", use_container_width=True, key="btn_single"):
        payload = {
            "CRIM": CRIM, "ZN": ZN, "INDUS": INDUS, "CHAS": CHAS, "NOX": NOX,
            "RM": RM, "AGE": AGE, "DIS": DIS, "RAD": 1.0, "TAX": TAX,
            "PTRATIO": PTRATIO, "B": B, "LSTAT": LSTAT
        }
        
        with st.spinner("Transmission des données à l'API et calcul en cours..."):
            try:
                response = requests.post(API_URL, json=payload)
                if response.status_code == 200:
                    result = response.json()
                    prediction_medv = result["prediction_MEDV"]
                    price_usd = result["estimation_price_usd"]
                    
                    st.session_state.predictions_history.append({
                        **payload, "prediction_MEDV": prediction_medv, "estimation_price_usd": price_usd
                    })
                    
                    st.balloons()
                    
                    with output_zone:
                        st.success("🎉 Calcul effectué avec succès !")
                        m1, m2 = st.columns(2)
                        m1.metric(label="Valeur Médiane de l'Indice (MEDV)", value=f"{prediction_medv} k$")
                        m2.metric(label="Prix Estimé Reconverti (USD)", value=f"{price_usd:,.2f} $")
                        
                        st.subheader("📊 Analyse des Caractéristiques")
                        
                        # Normalisation
                        min_vals = {"CRIM": 0, "ZN": 0, "INDUS": 0, "CHAS": 0, "NOX": 0.3, "RM": 1, "AGE": 0, "DIS": 1, "TAX": 100, "PTRATIO": 1, "B": 0, "LSTAT": 0}
                        max_vals = {"CRIM": 100, "ZN": 100, "INDUS": 100, "CHAS": 1, "NOX": 1, "RM": 15, "AGE": 100, "DIS": 15, "TAX": 800, "PTRATIO": 30, "B": 400, "LSTAT": 100}
                        
                        normalized_features = {}
                        for key, value in payload.items():
                            if key in min_vals:
                                norm = ((value - min_vals[key]) / (max_vals[key] - min_vals[key])) * 100
                                normalized_features[key] = max(0, min(100, norm))
                        
                        # Graphique isolé de la mémoire globale
                        fig1, ax1 = plt.subplots(figsize=(12, 6))
                        features_df = pd.DataFrame(list(normalized_features.items()), columns=["Caractéristique", "Valeur Normalisée (%)"])
                        colors = ["#FF6B6B" if v > 70 else "#FFA500" if v > 40 else "#4ECDC4" for v in features_df["Valeur Normalisée (%)"]]
                        
                        ax1.barh(features_df["Caractéristique"], features_df["Valeur Normalisée (%)"], color=colors)
                        ax1.set_xlabel("Valeur Normalisée (%)")
                        ax1.set_title("Profil des Caractéristiques du Bien", fontweight="bold")
                        ax1.set_xlim(0, 100)
                        
                        st.pyplot(fig1)
                        plt.close(fig1)  # Destruction immédiate de la figure en mémoire
                        
                        if LSTAT > 20 or TAX > 600:
                            st.warning("⚠️ Attention : Ce bien est impacté par des facteurs de forte décote (Fisc ou contexte socio-économique complexe).")
                else:
                    st.error(f"Erreur de l'API ({response.status_code})")
            except:
                st.error("❌ Impossible de contacter l'API FastAPI.")

# =====================================================================
# MODE 2 : IMPORT ET PRÉDICTION BATCH
# =====================================================================
elif mode == "Import Dataset":
    st.title("📂 Import Dataset et Prédictions Batch")
    uploaded_file = st.file_uploader("Sélectionnez un fichier CSV", type="csv", key="file_upload_batch")
    
    if uploaded_file is not None:
        df = pd.read_csv(uploaded_file)
        st.write(f"**{len(df)} biens détectés**")
        st.dataframe(df.head(10))
        
        if st.button("🔮 Générer les prédictions", type="primary", use_container_width=True, key="btn_batch"):
            with st.spinner("Traitement en cours..."):
                predictions = []
                progress_bar = st.progress(0)
                
                for idx, row in df.iterrows():
                    payload = {
                        "CRIM": row.get("CRIM", 0), "ZN": row.get("ZN", 0), "INDUS": row.get("INDUS", 0),
                        "CHAS": row.get("CHAS", 0), "NOX": row.get("NOX", 0.5), "RM": row.get("RM", 6),
                        "AGE": row.get("AGE", 65), "DIS": row.get("DIS", 3), "RAD": row.get("RAD", 1),
                        "TAX": row.get("TAX", 400), "PTRATIO": row.get("PTRATIO", 15), "B": row.get("B", 356),
                        "LSTAT": row.get("LSTAT", 10)
                    }
                    try:
                        response = requests.post(API_URL, json=payload)
                        if response.status_code == 200:
                            res = response.json()
                            rec = {**payload, "prediction_MEDV": res["prediction_MEDV"], "estimation_price_usd": res["estimation_price_usd"]}
                            predictions.append(rec)
                            st.session_state.predictions_history.append(rec)
                    except:
                        pass
                    progress_bar.progress((idx + 1) / len(df))
                
                if predictions:
                    st.success(f"✅ {len(predictions)} prédictions générées !")
                    pred_df = pd.DataFrame(predictions)
                    st.dataframe(pred_df)
                    st.download_button(label="📥 Télécharger les résultats (CSV)", data=pred_df.to_csv(index=False), file_name="predictions_batch.csv", mime="text/csv")

# =====================================================================
# MODE 3 : HISTORIQUE ET EXPORT
# =====================================================================
elif mode == "Historique & Export":
    st.title("📋 Historique des Prédictions")
    
    if len(st.session_state.predictions_history) > 0:
        history_df = pd.DataFrame(st.session_state.predictions_history)
        st.dataframe(history_df)
        
        st.subheader("📊 Statistiques du Modèle")
        col1, col2, col3, col4 = st.columns(4)
        col1.metric("Nombre de prédictions", len(history_df))
        col2.metric("Prix moyen (k$)", f"{history_df['prediction_MEDV'].mean():.2f}")
        col3.metric("Prix min (k$)", f"{history_df['prediction_MEDV'].min():.2f}")
        col4.metric("Prix max (k$)", f"{history_df['prediction_MEDV'].max():.2f}")
        
        # Graphique d'historique
        fig2, ax2 = plt.subplots(figsize=(12, 6))
        ax2.hist(history_df['prediction_MEDV'], bins=20, color='#2b5c8f', edgecolor='white', alpha=0.7)
        ax2.set_xlabel("Prix Médian (k$)")
        ax2.set_ylabel("Fréquence")
        ax2.set_title("Distribution des Prédictions", fontweight="bold")
        
        st.pyplot(fig2)
        plt.close(fig2)  # Libération stricte de la mémoire
        
        st.subheader("🎯 Précision du Modèle")
        st.info("""
        - **Type de modèle:** ElasticNet optimisé via Optuna
        - **R² Score d'entraînement:** ~0.7-0.8
        - **RMSE moyenne:** ~4-5 k$
        """)
        
        st.download_button(label="📥 Télécharger l'historique (CSV)", data=history_df.to_csv(index=False), file_name="predictions_history.csv", mime="text/csv")
        
        if st.button("🗑️ Effacer l'historique", key="btn_clear"):
            st.session_state.predictions_history = []
            st.rerun()
    else:
        st.info("📭 Aucune prédiction enregistrée pour le moment.")