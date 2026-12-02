"""Carga, validación y adaptación de series Loa para la versión final.

El proxy (18.260 filas para 2 bodegas y 5 SKU) es solo una serie de desarrollo.
La arquitectura productiva entrega al frontend una exportación diaria agregada
y versionada; la app no consulta directamente el ERP local. No se usan datos
personales de clientes.
"""

import os
from pathlib import Path
from typing import Optional, Union

import numpy as np
import pandas as pd

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT_DIR = os.path.dirname(BASE_DIR)
PROXY_CSV = os.path.join(ROOT_DIR, "train_loa.csv")
ERP_CSV = os.path.join(BASE_DIR, "data", "erp_loa_simulado.csv")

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
PRODUCTOS = tuple(MAPA_PRODUCTOS.values())
BODEGAS = tuple(MAPA_BODEGAS.values())
ERP_COLUMNS = ["date", "store", "sku", "sales", "stock"]


def generar_erp_simulado(
    proxy_path: Union[str, Path] = PROXY_CSV,
    output_path: Union[str, Path] = ERP_CSV,
    sobrescribir: bool = False,
) -> Path:
    """Crea una exportación agregada simulada, separada del CSV de origen."""
    destino = Path(output_path).expanduser().resolve()
    if destino.is_file() and not sobrescribir:
        return destino

    origen = Path(proxy_path).expanduser().resolve()
    if not origen.is_file():
        raise FileNotFoundError(f"No se encontró el CSV proxy: {origen}")
    raw = pd.read_csv(origen)
    requeridas = {"date", "store", "item", "sales"}
    if not requeridas.issubset(raw.columns):
        raise ValueError(f"El proxy debe contener estas columnas: {sorted(requeridas)}")

    data = raw[raw["store"].isin(MAPA_BODEGAS) & raw["item"].isin(MAPA_PRODUCTOS)].copy()
    data = data.rename(columns={"item": "sku", "sales": "sales"})
    data["store"] = data["store"].map(MAPA_BODEGAS)
    data["sku"] = data["sku"].map(MAPA_PRODUCTOS)
    data["date"] = pd.to_datetime(data["date"], errors="raise").dt.strftime("%Y-%m-%d")
    data["sales"] = pd.to_numeric(data["sales"], errors="raise").clip(lower=0).astype(int)
    data = data.sort_values(["store", "sku", "date"]).reset_index(drop=True)
    rolling = data.groupby(["store", "sku"], sort=False)["sales"].transform(
        lambda values: values.rolling(30, min_periods=1).mean()
    )
    data["stock"] = np.ceil(rolling * 3).astype(int)
    data["scenario_index"] = data.groupby(["store", "sku"], sort=False).cumcount()

    # Escenarios deterministas: quiebre con venta cero y cobertura holgada.
    quiebre = data["scenario_index"].mod(127).eq(0)
    data.loc[quiebre, ["sales", "stock"]] = 0
    cobertura = data["scenario_index"].mod(127).eq(1)
    data.loc[cobertura, "stock"] = np.maximum(
        data.loc[cobertura, "sales"] * 4 + 100, data.loc[cobertura, "sales"] + 1
    )
    agotado_durante_dia = data["scenario_index"].mod(127).eq(2)
    data.loc[agotado_durante_dia, "stock"] = 0
    data = data.drop(columns=["scenario_index"])[ERP_COLUMNS]
    destino.parent.mkdir(parents=True, exist_ok=True)
    data.to_csv(destino, index=False)
    return destino


def _normalizar_columnas(data: pd.DataFrame) -> pd.DataFrame:
    data = data.copy()
    data.columns = [str(column).strip().lower() for column in data.columns]
    aliases = {
        "fecha": "date", "ds": "date", "bodega": "store", "producto": "sku",
        "item": "sku", "cantidad_vendida": "sales", "y": "sales",
    }
    data = data.rename(columns={column: aliases[column] for column in data.columns if column in aliases})
    if "store" in data and pd.api.types.is_numeric_dtype(data["store"]):
        data["store"] = data["store"].replace(MAPA_BODEGAS)
    if "sku" in data and pd.api.types.is_numeric_dtype(data["sku"]):
        data["sku"] = data["sku"].replace(MAPA_PRODUCTOS)
    if "stock" not in data:
        data["stock"] = np.nan
    faltantes = set(ERP_COLUMNS) - set(data.columns)
    if faltantes:
        raise ValueError(f"Faltan columnas requeridas: {sorted(faltantes)}")
    data = data[ERP_COLUMNS]
    data["date"] = pd.to_datetime(data["date"], errors="coerce")
    for column in ("sales", "stock"):
        data[column] = pd.to_numeric(data[column], errors="coerce")
    if data["date"].isna().any() or data[["store", "sku", "sales"]].isna().any().any():
        raise ValueError("Hay fechas, bodega, SKU o ventas inválidas o vacías.")
    if (data["sales"] < 0).any() or (data["stock"].dropna() < 0).any():
        raise ValueError("Ventas y stock deben ser valores no negativos.")
    if data.duplicated(["date", "store", "sku"]).any():
        raise ValueError("Hay fechas duplicadas para una combinación de bodega y SKU.")
    return data.sort_values(["store", "sku", "date"]).reset_index(drop=True)


def imputar_quiebres_stock(data: pd.DataFrame) -> pd.DataFrame:
    """Imputa solo días sales=0 y stock=0 con mediana histórica del weekday."""
    result = data.copy()
    result["sales"] = pd.to_numeric(result["sales"], errors="raise").astype(float)
    result["sales_imputed"] = False
    if result.empty or result["stock"].isna().all():
        return result
    result["date"] = pd.to_datetime(result["date"])
    result["_weekday"] = result["date"].dt.dayofweek
    for _, indices in result.groupby(["store", "sku"], sort=False).groups.items():
        group = result.loc[indices]
        outage = group["sales"].eq(0) & group["stock"].eq(0)
        if not outage.any():
            continue
        baseline = group.loc[~outage & group["sales"].gt(0)].groupby(
            group.loc[~outage & group["sales"].gt(0), "_weekday"]
        )["sales"].median()
        fallback = float(group.loc[~outage & group["sales"].gt(0), "sales"].median()) if (~outage & group["sales"].gt(0)).any() else 0.0
        for index in group.index[outage]:
            weekday = int(result.at[index, "_weekday"])
            replacement = baseline.get(weekday, np.nan)
            if pd.isna(replacement):
                replacement = fallback
            result.at[index, "sales"] = max(0.0, float(replacement))
            result.at[index, "sales_imputed"] = True
    return result.drop(columns=["_weekday"])


def cargar_datos(
    source_mode: str = "erp_simulado",
    proxy_path: Optional[Union[str, Path]] = None,
    erp_path: Optional[Union[str, Path]] = None,
    imputar: bool = True,
) -> pd.DataFrame:
    """Carga la serie proxy o la exportación ERP simulada validada."""
    if source_mode not in {"proxy_csv", "erp_simulado"}:
        raise ValueError("source_mode debe ser 'proxy_csv' o 'erp_simulado'.")
    if source_mode == "proxy_csv":
        path = Path(proxy_path).expanduser().resolve() if proxy_path else Path(PROXY_CSV)
        if not path.is_file():
            raise FileNotFoundError(f"No se encontró el CSV proxy: {path}")
        raw = pd.read_csv(path)
        if not {"date", "store", "item", "sales"}.issubset(raw.columns):
            raise ValueError("El proxy debe contener date, store, item y sales.")
        raw = raw[raw["store"].isin(MAPA_BODEGAS) & raw["item"].isin(MAPA_PRODUCTOS)].copy()
        raw = raw.rename(columns={"item": "sku"})
        raw["store"] = raw["store"].map(MAPA_BODEGAS)
        raw["sku"] = raw["sku"].map(MAPA_PRODUCTOS)
        raw["stock"] = np.nan
        data = _normalizar_columnas(raw)
    else:
        path = Path(erp_path).expanduser().resolve() if erp_path else Path(ERP_CSV)
        if not path.is_file():
            generar_erp_simulado(output_path=path)
        data = _normalizar_columnas(pd.read_csv(path))
        if data["stock"].isna().any():
            raise ValueError("La exportación ERP debe informar stock para todas las filas.")
    data["source_mode"] = source_mode
    data = imputar_quiebres_stock(data) if imputar else data.assign(sales_imputed=False)
    return data
