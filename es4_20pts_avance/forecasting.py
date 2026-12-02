"""Pronóstico inicial para el prototipo del hito intermedio."""

import logging
from typing import Any, Dict, Tuple

import numpy as np
import pandas as pd
from prophet import Prophet
from sklearn.metrics import mean_absolute_error, mean_absolute_percentage_error

logging.getLogger("cmdstanpy").setLevel(logging.WARNING)
logging.getLogger("prophet").setLevel(logging.WARNING)


def _mape_seguro(actual: pd.Series, predicho: pd.Series) -> float:
    validos = actual.notna() & predicho.notna() & actual.ne(0)
    if not validos.any():
        return 0.0
    return float(mean_absolute_percentage_error(actual[validos], predicho[validos]) * 100)


def _metricas(actual: pd.Series, predicho: pd.Series) -> Tuple[float, float]:
    return (
        float(mean_absolute_error(actual, predicho)),
        _mape_seguro(actual.reset_index(drop=True), predicho.reset_index(drop=True)),
    )


def ejecutar_pronostico(
    df_serie: pd.DataFrame,
    horizonte_dias: int = 30,
    usar_feriados_cl: bool = False,
    stock_actual: float = 0,
) -> Tuple[pd.DataFrame, pd.DataFrame, Dict[str, Any]]:
    """Entrena Prophet y compara con una línea base de promedio móvil de 30 días."""
    if not 1 <= int(horizonte_dias) <= 365:
        raise ValueError("El horizonte debe estar entre 1 y 365 días.")
    if not np.isfinite(stock_actual) or stock_actual < 0:
        raise ValueError("El stock actual debe ser un número finito no negativo.")

    serie = df_serie[["ds", "y"]].copy()
    serie["ds"] = pd.to_datetime(serie["ds"], errors="coerce")
    serie["y"] = pd.to_numeric(serie["y"], errors="coerce")
    serie = serie.dropna().sort_values("ds").drop_duplicates("ds", keep="last").reset_index(drop=True)
    if len(serie) < 3:
        raise ValueError("Se requieren al menos 3 observaciones válidas para pronosticar.")
    if (serie["y"] < 0).any():
        raise ValueError("Las ventas no pueden ser negativas.")

    validacion = min(30, max(1, len(serie) // 5))
    if len(serie) - validacion < 2:
        raise ValueError("No hay suficientes observaciones para entrenamiento y validación.")
    train = serie.iloc[:-validacion].copy()
    test = serie.iloc[-validacion:].copy()
    manual = np.repeat(float(train["y"].tail(30).mean()), len(test))
    mae_manual, mape_manual = _metricas(test["y"], pd.Series(manual))

    modelo_val = Prophet(
        yearly_seasonality=True,
        weekly_seasonality=True,
        daily_seasonality=False,
    )
    if usar_feriados_cl:
        modelo_val.add_country_holidays(country_name="CL")
    modelo_val.fit(train)
    fechas_val = pd.DataFrame({"ds": test["ds"]})
    pred_val = modelo_val.predict(fechas_val)["yhat"].clip(lower=0).reset_index(drop=True)
    mae_ia, mape_ia = _metricas(test["y"].reset_index(drop=True), pred_val)

    modelo = Prophet(
        yearly_seasonality=True,
        weekly_seasonality=True,
        daily_seasonality=False,
    )
    if usar_feriados_cl:
        modelo.add_country_holidays(country_name="CL")
    modelo.fit(serie)
    futuro = modelo.make_future_dataframe(periods=int(horizonte_dias), freq="D")
    pronostico = modelo.predict(futuro).tail(int(horizonte_dias))
    pronostico = pronostico[["ds", "yhat", "yhat_lower", "yhat_upper"]].copy()
    pronostico[["yhat", "yhat_lower", "yhat_upper"]] = pronostico[
        ["yhat", "yhat_lower", "yhat_upper"]
    ].clip(lower=0)

    demanda_base = float(pronostico["yhat"].sum())
    metricas = {
        "mae_manual": mae_manual,
        "mape_manual": mape_manual,
        "mae_ia": mae_ia,
        "mape_ia": mape_ia,
        "precision_ia": max(0.0, 100.0 - mape_ia),
        "demanda_base": int(round(demanda_base)),
        "compra_neta": max(0, round(demanda_base - float(stock_actual))),
    }
    return serie, pronostico, metricas
