"""Modelo Prophet, evaluación y recomendación de compra para el cierre ES4."""

import logging
from typing import Any, Dict, Optional, Tuple

import numpy as np
import pandas as pd
from prophet import Prophet
from sklearn.metrics import mean_absolute_error, mean_absolute_percentage_error

logging.getLogger("cmdstanpy").setLevel(logging.WARNING)
logging.getLogger("prophet").setLevel(logging.WARNING)


def _ciclos(data: pd.DataFrame) -> pd.DataFrame:
    data = data.copy()
    day = data["ds"].dt.day
    data["ciclo_abastecimiento"] = (
        (day <= 5) | day.between(14, 16) | day.between(27, 31)
    ).astype(float)
    data["ciclo_quincenal"] = np.sin(2 * np.pi * (day - 1) / 15)
    return data


def _mape_seguro(real: pd.Series, estimado: pd.Series) -> float:
    validos = real.notna() & estimado.notna() & real.ne(0)
    if not validos.any():
        return 0.0
    return float(mean_absolute_percentage_error(real[validos], estimado[validos]) * 100)


def _crear_modelo(
    usar_feriados_cl: bool,
    usar_ciclo_minero: bool,
    changepoint_prior_scale: float,
    seasonality_prior_scale: float,
) -> Prophet:
    if changepoint_prior_scale <= 0 or seasonality_prior_scale <= 0:
        raise ValueError("Los hiperparámetros Prophet deben ser positivos.")
    modelo = Prophet(
        yearly_seasonality=True,
        weekly_seasonality=True,
        daily_seasonality=False,
        changepoint_prior_scale=float(changepoint_prior_scale),
        seasonality_prior_scale=float(seasonality_prior_scale),
    )
    if usar_feriados_cl:
        modelo.add_country_holidays(country_name="CL")
    if usar_ciclo_minero:
        modelo.add_regressor("ciclo_abastecimiento")
        modelo.add_regressor("ciclo_quincenal")
    return modelo


def calcular_compra_neta(
    demanda_base: float,
    stock_actual: float,
    demanda_anti_merma: Optional[float] = None,
    demanda_anti_quiebre: Optional[float] = None,
) -> Dict[str, int]:
    if not np.isfinite(stock_actual) or stock_actual < 0:
        raise ValueError("El stock actual debe ser un número finito no negativo.")
    base = max(0, round(float(demanda_base) - float(stock_actual)))
    lower = max(0, round(float(demanda_anti_merma or 0) - float(stock_actual)))
    upper = max(0, round(float(demanda_anti_quiebre or 0) - float(stock_actual)))
    return {"compra_neta": base, "compra_anti_merma": lower, "compra_anti_quiebre": upper}


def ejecutar_pronostico(
    df_serie: pd.DataFrame,
    horizonte_dias: int = 30,
    usar_feriados_cl: bool = True,
    usar_ciclo_minero: bool = True,
    changepoint_prior_scale: float = 0.05,
    seasonality_prior_scale: float = 10.0,
    imputar_quiebres: bool = True,
    stock_actual: float = 0,
    dias_val: int = 30,
) -> Tuple[pd.DataFrame, pd.DataFrame, Dict[str, Any]]:
    """Valida contra promedio móvil 30d y entrena el modelo final."""
    if not 1 <= int(horizonte_dias) <= 365:
        raise ValueError("El horizonte debe estar entre 1 y 365 días.")
    serie = df_serie.copy()
    if {"date", "sales"}.issubset(serie.columns):
        serie = serie.rename(columns={"date": "ds", "sales": "y"})
    serie["ds"] = pd.to_datetime(serie["ds"], errors="coerce")
    serie["y"] = pd.to_numeric(serie["y"], errors="coerce")
    if imputar_quiebres and {"stock", "sales_imputed"}.issubset(serie.columns):
        outage = serie["y"].eq(0) & serie["stock"].eq(0)
        if outage.any():
            serie.loc[outage, "y"] = np.nan
    serie = serie[["ds", "y"]].dropna().sort_values("ds").drop_duplicates("ds", keep="last").reset_index(drop=True)
    if len(serie) < 35:
        raise ValueError("Se requieren al menos 35 observaciones válidas para evaluar y pronosticar.")
    if (serie["y"] < 0).any():
        raise ValueError("La demanda no puede ser negativa.")
    if not np.isfinite(stock_actual) or stock_actual < 0:
        raise ValueError("El stock actual debe ser un número finito no negativo.")

    dias_val = min(max(1, int(dias_val)), len(serie) - 2)
    train, test = serie.iloc[:-dias_val].copy(), serie.iloc[-dias_val:].copy()
    manual_pred = pd.Series(
        np.repeat(float(train["y"].tail(30).mean()), len(test)), dtype=float
    )
    mae_manual = float(mean_absolute_error(test["y"], manual_pred))
    mape_manual = _mape_seguro(test["y"].reset_index(drop=True), manual_pred)

    train_features = _ciclos(train)
    test_features = _ciclos(test)
    model_eval = _crear_modelo(
        usar_feriados_cl, usar_ciclo_minero, changepoint_prior_scale, seasonality_prior_scale
    )
    model_eval.fit(train_features)
    eval_forecast = model_eval.predict(test_features)
    pred_eval = eval_forecast["yhat"].clip(lower=0).reset_index(drop=True)
    mae_ia = float(mean_absolute_error(test["y"].reset_index(drop=True), pred_eval))
    mape_ia = _mape_seguro(test["y"].reset_index(drop=True), pred_eval)

    train_full = _ciclos(serie)
    model = _crear_modelo(
        usar_feriados_cl, usar_ciclo_minero, changepoint_prior_scale, seasonality_prior_scale
    )
    model.fit(train_full)
    future = _ciclos(model.make_future_dataframe(periods=int(horizonte_dias), freq="D"))
    forecast = model.predict(future).tail(int(horizonte_dias))
    forecast = forecast[["ds", "yhat", "yhat_lower", "yhat_upper"]].copy().reset_index(drop=True)
    forecast[["yhat", "yhat_lower", "yhat_upper"]] = forecast[
        ["yhat", "yhat_lower", "yhat_upper"]
    ].clip(lower=0)

    demanda = float(forecast["yhat"].sum())
    lower = float(forecast["yhat_lower"].sum())
    upper = float(forecast["yhat_upper"].sum())
    compras = calcular_compra_neta(demanda, stock_actual, lower, upper)
    metricas = {
        "mae_manual": mae_manual,
        "mape_manual": mape_manual,
        "mae_ia": mae_ia,
        "mape_ia": mape_ia,
        "precision_ia": max(0.0, 100.0 - mape_ia),
        "demanda_base": int(round(demanda)),
        "demanda_anti_merma": int(round(lower)),
        "demanda_anti_quiebre": int(round(upper)),
        **compras,
    }
    return serie, forecast, metricas
