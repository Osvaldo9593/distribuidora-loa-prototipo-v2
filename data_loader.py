import gdown
import numpy as np
import pandas as pd

FILE_ID = "1yqcyvuKLfwBkg34Lr3OwsEl0AzD4K3Gi"
DRIVE_URL = f"https://drive.google.com/uc?id={FILE_ID}"

MAPA_BODEGAS = {
    1: "Bodega Antofagasta",
    2: "Bodega Calama",
}

MAPA_PRODUCTOS = {
    1: "Arroz Grado 1 (Saco 25kg)",
    2: "Aceite Vegetal (Bidón 20L)",
    3: "Harina Panadera (Saco 25kg)",
    4: "Pechuga de Pollo Congelada (Caja 15kg)",
    5: "Papas Prefritas Congeladas (Caja 10kg)",
}


def descargar_y_mapear_dataset(output_path: str = "train_loa.csv") -> pd.DataFrame:
    gdown.download(DRIVE_URL, output_path, quiet=True)
    df_raw = pd.read_csv(output_path, parse_dates=["date"])

    df_loa = df_raw[
        df_raw["store"].isin(MAPA_BODEGAS.keys()) & df_raw["item"].isin(MAPA_PRODUCTOS.keys())
    ].copy()

    df_loa["Bodega"] = df_loa["store"].map(MAPA_BODEGAS)
    df_loa["Producto"] = df_loa["item"].map(MAPA_PRODUCTOS)
    df_loa = df_loa.rename(
        columns={"date": "Fecha", "item": "ID_Producto", "sales": "Cantidad_Vendida"}
    )[["Fecha", "Bodega", "ID_Producto", "Producto", "Cantidad_Vendida"]]
    return df_loa.sort_values("Fecha").reset_index(drop=True)


def extraer_serie_custom(df_custom: pd.DataFrame, bodega_sel: str, producto_sel: str) -> pd.DataFrame:
    col_fecha = "Fecha" if "Fecha" in df_custom.columns else df_custom.columns[0]
    col_val = "Cantidad_Vendida" if "Cantidad_Vendida" in df_custom.columns else df_custom.columns[-1]

    sub = df_custom.copy()
    if "Bodega" in sub.columns:
        sub = sub[sub["Bodega"] == bodega_sel]
    if "Producto" in sub.columns:
        sub = sub[sub["Producto"] == producto_sel]

    serie = sub[[col_fecha, col_val]].rename(columns={col_fecha: "ds", col_val: "y"})
    serie["ds"] = pd.to_datetime(serie["ds"])
    return serie


def limpiar_y_enriquecer(df_serie: pd.DataFrame, imputar_quiebres: bool = True) -> pd.DataFrame:
    df = df_serie.copy()
    df["ds"] = pd.to_datetime(df["ds"])
    df = df.sort_values("ds").set_index("ds")
    df["y"] = pd.to_numeric(df["y"], errors="coerce")

    if imputar_quiebres:
        mediana = df["y"].median()
        umbral_quiebre = max(1.0, mediana * 0.25)
        df.loc[df["y"] < umbral_quiebre, "y"] = np.nan

    df["y"] = df["y"].interpolate(method="time").bfill().ffill()
    df = df.reset_index()

    dia = df["ds"].dt.day
    df["ciclo_abastecimiento"] = ((dia <= 5) | ((dia >= 14) & (dia <= 16)) | (dia >= 27)).astype(float)
    return df