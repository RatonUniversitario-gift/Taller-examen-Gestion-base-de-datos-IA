import pandas as pd

def cargar_datos(ruta: str) -> pd.DataFrame:
    df = pd.read_parquet(ruta)
    print(f"Datos cargados: {df.shape[0]:,} filas, {df.shape[1]} columnas")
    print("\n--- Head ---")
    print(df.head())
    print("\n--- Info ---")
    df.info()
    print("\n--- Nulos ---")
    print(df.isnull().sum())
    return df