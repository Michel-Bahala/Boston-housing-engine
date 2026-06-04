import joblib
import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

# =====================================================================
# 1. CONFIGURATION ET CHARGEMENT DU MODÈLE
# =====================================================================

app = FastAPI(
    title="Boston Housing Prediction API",
    description="API de production pour l'estimation des prix immobiliers basée sur un modèle ElasticNet optimisé.",
    version="1.0.0"
)

# Chargement du pipeline complet (Polynômes + Scaler + Modèle)
try:
    model_pipeline = joblib.load("Bosto_model.pkl")
except Exception as e:
    raise RuntimeError(f"Erreur lors du chargement du modèle : {e}")

# =====================================================================
# 2. SCHÉMA DE DONNÉES DE PRODUCTION (PYDANTIC)
# =====================================================================

class HouseFeatures(BaseModel):
    CRIM: float = Field(..., description="Taux de criminalité par habitant", example=0.00632)
    ZN: float = Field(..., description="Proportion de terrains résidentiels (>25k sq.ft)", example=18.0)
    INDUS: float = Field(..., description="Proportion de zones industrielles", example=2.31)
    CHAS: int = Field(..., description="Proximité du fleuve Charles (0 ou 1)", example=0, ge=0, le=1)
    NOX: float = Field(..., description="Concentration de polluants (oxydes d'azote)", example=0.538)
    RM: float = Field(..., description="Nombre moyen de pièces par logement", example=6.575)
    AGE: float = Field(..., description="Proportion de logements construits avant 1940", example=65.2)
    DIS: float = Field(..., description="Distance pondérée aux centres d'emploi", example=4.090)
    RAD: float = Field(..., description="Indice d'accessibilité aux autoroutes", example=1.0)
    TAX: float = Field(..., description="Taux d'imposition foncière", example=296.0)
    PTRATIO: float = Field(..., description="Ratio élèves-enseignant", example=15.3)
    B: float = Field(..., description="Indicateur démographique historique", example=396.90)
    LSTAT: float = Field(..., description="Pourcentage de statut social bas", example=4.98)
    
# =====================================================================
# 3. ENDPOINTS (POINTS D'ACCÈS)
# =====================================================================

@app.get("/")
def home():
    return {"status":"healthy", "model_loaded": True}

@app.post("/predict")
def predict_price(features: HouseFeatures):
    try:
       data_dict = features.dict()
       # Créer un DataFrame avec les colonnes brutes
       df_input = pd.DataFrame([data_dict])
       
       # Appliquer l'ingénierie des caractéristiques (EXACTEMENT comme dans le notebook)
       df_input["CRIM_LOG"] = np.log1p(df_input["CRIM"])
       df_input["LSTAT_2"] = df_input["LSTAT"] ** 2
       df_input["DIS_LSTAT"] = df_input["DIS"] * df_input["LSTAT"]
       df_input["PTRATIO_LSTAT"] = df_input["PTRATIO"] * df_input["LSTAT"]
       df_input["INDUS_NOX_INT"] = df_input["NOX"] * df_input["INDUS"]
       df_input["QUARTIER_PREMIUM"] = df_input["RM"] / (df_input["PTRATIO"] + 1)
       
       # S'assurer de l'ordre exact des colonnes attendues par le pipeline
       expected_columns = [
            "CRIM", "ZN", "INDUS", "CHAS", "NOX", "RM", "AGE", "DIS", "RAD", 
            "TAX", "PTRATIO", "B", "LSTAT", "CRIM_LOG", "LSTAT_2", "DIS_LSTAT", 
            "PTRATIO_LSTAT", "INDUS_NOX_INT", "QUARTIER_PREMIUM"
        ]
       df_input = df_input[expected_columns]
       
       # Le pipeline gère le PolynomialFeatures, StandardScaler et ElasticNet
       prediction = model_pipeline.predict(df_input)[0]
       return {
           "prediction_MEDV": round(float(prediction), 4),
           "estimation_price_usd": round(float(prediction) * 1000, 2)
       }
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Erreur lors de la prédiction : {str(e)}")
        
    
    