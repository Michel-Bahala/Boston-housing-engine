import joblib
import numpy as np
import pandas as pd

model = joblib.load('Bosto_model.pkl')

# Essayer de voir les features attendues après PolynomialFeatures
poly = model.named_steps['poly']
print("PolynomialFeatures config:", poly)
print("Degree:", poly.degree)
print("Include bias:", poly.include_bias)

# Créer un exemple avec les colonnes attendues
test_features = ["ZN", "INDUS", "CHAS", "NOX", "RM", "AGE", "DIS", "RAD", "TAX", "PTRATIO", "B", "LSTAT", "CRIM_LOG"]
test_data = np.ones((1, len(test_features)))
test_df = pd.DataFrame(test_data, columns=test_features)

# Appliquer PolynomialFeatures
poly_features = poly.fit_transform(test_df)
feature_names = poly.get_feature_names_out(test_features)
print(f"\nNombre de features après poly: {len(feature_names)}")
print(f"\nPremiers noms de features:\n{feature_names[:20]}")
