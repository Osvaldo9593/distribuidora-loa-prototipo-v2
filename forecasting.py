import logging
import numpy as np
import pandas as pd
from prophet import Prophet
from sklearn.metrics import mean_absolute_error, mean_absolute_percentage_error

from data_loader import limpiar_y_enriquecer

logging.getLogger("cmdstanpy").setLevel(logging.WARNING)
logging.getLogger("prophet").setLevel(logging.WARNING)


def _construir_prophet(
    usar_feriados_cl: bool,
    usar_ciclo_minero: bool,
    changepoint_prior: float,
) -> Prophet:
    modelo = Prophet(
        yearly_seasonality=True,
        weekly_seasonality=True,
        daily_seasonality=False,
        changepoint_prior_scale=changepoint_prior,
    )
    if usar_feriados_cl:
        modelo.add_country_holidays(country_name="CL")
    if usar_ciclo_minero:
        modelo.add_regressor("ciclo_abastecimiento")
    return modelo


def _agregar_regresor_futuro(df_futuro: pd.DataFrame, usar_ciclo_minero: bool) -> pd.DataFrame:
    if usar_ciclo_minero:
        dia = df_futuro["ds"].dt.day
        df_futuro["ciclo_abastecimiento"] = ((dia <= 5) | ((dia >= 14) & (dia <= 16)) | (dia >= 27)).astype(float)
    return df_futuro


def ejecutar_pronostico(
    df_serie: pd.DataFrame,
    horizonte_dias: int,
    usar_feriados_cl: bool,
    usar_ciclo_minero: bool,
    changepoint_prior: float,
    imputar_quiebres: bool,
    dias_val: int = 30,
):
    df_prep = limpiar_y_enriquecer(df_serie, imputar_quiebres=imputar_quiebres)

    train_df = df_prep.iloc[:-dias_val].copy()
    val_df = df_prep.iloc[-dias_val:].copy()

    pred_manual = np.repeat(train_df["y"].tail(30).mean(), len(val_df))
    mae_manual = mean_absolute_error(val_df["y"], pred_manual)
    mape_manual = mean_absolute_percentage_error(val_df["y"], pred_manual) * 100

    m_val = _construir_prophet(usar_feriados_cl, usar_ciclo_minero, changepoint_prior)
    m_val.fit(train_df)
    futuro_val = _agregar_regresor_futuro(m_val.make_future_dataframe(periods=dias_val), usar_ciclo_minero)
    pred_val = m_val.predict(futuro_val).tail(dias_val)

    mae_ia = mean_absolute_error(val_df["y"], pred_val["yhat"])
    mape_ia = mean_absolute_percentage_error(val_df["y"], pred_val["yhat"]) * 100

    m_final = _construir_prophet(usar_feriados_cl, usar_ciclo_minero, changepoint_prior)
    m_final.fit(df_prep)
    futuro = _agregar_regresor_futuro(m_final.make_future_dataframe(periods=horizonte_dias), usar_ciclo_minero)
    pronostico = m_final.predict(futuro)

    pred_futura = pronostico.tail(horizonte_dias)[["ds", "yhat", "yhat_lower", "yhat_upper"]].copy()
    for col in ["yhat", "yhat_lower", "yhat_upper"]:
        pred_futura[col] = pred_futura[col].clip(lower=0)

    metricas = {
        "mae_manual": mae_manual,
        "mape_manual": mape_manual,
        "mae_ia": mae_ia,
        "mape_ia": mape_ia,
        "precision_ia": max(0.0, 100.0 - mape_ia),
    }
    return df_prep, pred_futura, metricas