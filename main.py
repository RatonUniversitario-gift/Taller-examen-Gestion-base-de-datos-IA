import os
import numpy as np
import pandas as pd
from src.data_loader import cargar_datos
from src.cleaning import limpiar_datos
from src.features import crear_features
from src.preprocessing import preparar_train_test
from src.modeling import entrenar_modelos, evaluar_modelos, guardar_modelos, cargar_modelos

RUTA = "data/raw/yellow_tripdata_2024-01.parquet"

df_raw   = cargar_datos(RUTA)
df_clean = limpiar_datos(df_raw)
df       = crear_features(df_clean)

X_train, X_test, y_train, y_test = preparar_train_test(df)

if os.path.exists("models/RandomForest.pkl"):
    print("Modelos ya existen, cargando...")
    modelos = cargar_modelos()
else:
    modelos = entrenar_modelos(X_train, y_train)
    guardar_modelos(modelos)

metricas = evaluar_modelos(modelos, X_test, y_test)

os.makedirs("data/outputs", exist_ok=True)

metricas.to_csv("data/outputs/metricas_modelos.csv", index=False)
print("Métricas guardadas.")

mejor_modelo = modelos["RandomForest"]
y_pred = mejor_modelo.predict(X_test)

predicciones = pd.DataFrame({
    "y_real": y_test.values,
    "y_pred": y_pred,
    "error":  np.abs(y_test.values - y_pred)
})
predicciones.to_csv("data/outputs/predicciones.csv", index=False)
print("Predicciones guardadas.")