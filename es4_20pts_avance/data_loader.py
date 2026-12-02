"""Carga inicial para el hito intermedio; usa exclusivamente la serie proxy.

El subconjunto de desarrollo corresponde a 18.260 registros diarios adaptados
del Store Item Demand Forecasting Challenge. La ingesta corporativa simulada
desde una exportación ERP agregada queda planificada para la versión final.
No se cargan ni procesan datos personales de clientes.
"""

import os
from pathlib import Path
from typing import Optional, Union

import pandas as pd

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_CSV = os.path.join(BASE_DIR, "data", "loa_avance_muestra.csv")
FALLBACK_CSV = os.path.join(BASE_DIR, "..", "train_loa.csv")

MAPA_BODEGAS = {
    1: "Antofagasta",
    2: "Calama",
}
MAPA_PRODUCTOS = {
    1: "Arroz Grado 1 (Saco 25kg)",
    2: "Aceite Vegetal (Bidón 20L)",
    3: "Harina Panadera (Saco 25kg)",
    4: "Pechuga de Pollo Congelada (Caja 15kg)",
    5: "Papas Prefritas Congeladas (Caja 10kg)",
}
_ALIASES = {
    "fecha": "ds",
    "date": "ds",
    "ds": "ds",
    "bodega": "store",
    "store": "store",
    "producto": "sku",
    "sku": "sku",
    "item": "sku",
    "cantidad_vendida": "y",
    "sales": "y",
    "y": "y",
}


def _normalizar(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df.columns = [str(column).strip().lower() for column in df.columns]
    df = df.rename(columns={column: _ALIASES[column] for column in df.columns if column in _ALIASES})

    if "ds" not in df or "y" not in df:
        raise ValueError("El CSV debe incluir fecha (Fecha/ds/date) y ventas (Cantidad_Vendida/y/sales).")

    if "store" in df.columns:
        df["store"] = df["store"].replace(MAPA_BODEGAS)
    if "sku" in df.columns:
        df["sku"] = df["sku"].replace(MAPA_PRODUCTOS)
    if "store" not in df.columns:
        df["store"] = "Bodega General"
    if "sku" not in df.columns:
        df["sku"] = "SKU general"

    df["ds"] = pd.to_datetime(df["ds"], errors="coerce")
    df["y"] = pd.to_numeric(df["y"], errors="coerce")
    df = df.dropna(subset=["ds", "y"])
    df = df[df["y"] > 0]
    df = df.sort_values("ds").reset_index(drop=True)
    return df[["ds", "store", "sku", "y"]]


def cargar_datos(origen: Optional[Union[str, Path, pd.DataFrame]] = None) -> pd.DataFrame:
    """Carga la muestra local, el proxy raíz como respaldo o un CSV del usuario."""
    if isinstance(origen, pd.DataFrame):
        raw = origen
    else:
        if origen:
            csv_path = os.path.abspath(os.path.expanduser(os.fspath(origen)))
        elif os.path.isfile(DATA_CSV):
            csv_path = DATA_CSV
        elif os.path.isfile(FALLBACK_CSV):
            csv_path = FALLBACK_CSV
        else:
            raise FileNotFoundError(
                f"No se encontró la muestra ({DATA_CSV}) ni el respaldo ({FALLBACK_CSV})."
            )
        raw = pd.read_csv(csv_path)

    columns = {str(column).strip().lower() for column in raw.columns}
    if {"date", "store", "item", "sales"}.issubset(columns):
        raw.columns = [str(column).strip().lower() for column in raw.columns]
        raw = raw[
            raw["store"].isin(MAPA_BODEGAS) & raw["item"].isin(MAPA_PRODUCTOS)
        ].copy()
        raw = raw.rename(columns={"date": "ds", "item": "sku", "sales": "y"})
    return _normalizar(raw)
