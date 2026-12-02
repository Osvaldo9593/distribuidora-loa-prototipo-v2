"""Batería reproducible de 10 casos de aceptación ES4."""

from typing import Dict, List

import numpy as np
import pandas as pd

from data_loader import BODEGAS, PRODUCTOS, cargar_datos
from forecasting import calcular_compra_neta, ejecutar_pronostico


def ejecutar_10_casos_prueba(horizonte_dias: int = 30) -> pd.DataFrame:
    """Ejecuta los diez casos (5 SKU por bodega) y devuelve evidencia tabular."""
    casos: List[Dict[str, str]] = []
    for index, producto in enumerate(PRODUCTOS, start=1):
        casos.append(_ejecutar_caso(index, BODEGAS[0], producto, "erp_simulado", horizonte_dias))
    for index, producto in enumerate(PRODUCTOS, start=6):
        casos.append(_ejecutar_caso(index, BODEGAS[1], producto, "proxy_csv", horizonte_dias))
    return pd.DataFrame(
        casos,
        columns=["Caso #", "Entrada", "Resultado esperado", "Resultado obtenido", "Estado"],
    )


def _ejecutar_caso(
    numero: int, bodega: str, producto: str, source_mode: str, horizonte: int
) -> Dict[str, str]:
    identificador = f"CP-{numero:02d}"
    esperados = {
        1: "ERP: quiebre imputado, ciclo/feriados activos y compra=0 con stock holgado.",
        2: "ERP: quiebre imputado, ciclo/feriados activos y compra=0 con stock holgado.",
        3: "ERP: quiebre imputado, ciclo/feriados activos y compra=0 con stock holgado.",
        4: "ERP: quiebre imputado, ciclo/feriados activos y compra=0 con stock holgado.",
        5: "ERP: quiebre imputado, ciclo/feriados activos y compra=0 con stock holgado.",
        6: "Proxy Calama: horizonte 14d, stock cero y compra no negativa.",
        7: "Proxy Calama: rechazo controlado de stock negativo.",
        8: "Proxy Calama: exportación CSV con columnas del pronóstico.",
        9: "Proxy Calama: cálculo finito y no negativo de MAE/MAPE.",
        10: "Proxy Calama: horizontes comparables de 14d y 30d.",
    }
    esperado = esperados[numero]
    try:
        data = cargar_datos(source_mode=source_mode, imputar=True)
        subset = data[(data["store"] == bodega) & (data["sku"] == producto)].copy()
        if subset.empty:
            raise ValueError("No hay datos para bodega/SKU.")

        h = 14 if numero == 6 else horizonte
        stock = 0 if numero == 6 else 10**9
        _, forecast, metrics = ejecutar_pronostico(
            subset.rename(columns={"sales": "y", "date": "ds"}),
            horizonte_dias=h,
            usar_feriados_cl=True,
            usar_ciclo_minero=True,
            changepoint_prior_scale=0.05,
            seasonality_prior_scale=10.0,
            imputar_quiebres=True,
            stock_actual=stock,
        )
        checks = [
            len(forecast) == h,
            np.isfinite([metrics["mae_manual"], metrics["mape_manual"], metrics["mae_ia"], metrics["mape_ia"]]).all(),
            (forecast["yhat_lower"] <= forecast["yhat_upper"]).all(),
        ]
        if numero <= 5:
            checks.append(metrics["compra_neta"] == 0)
            checks.append(bool(subset["sales_imputed"].any()))
        if numero == 6:
            checks.append(metrics["compra_neta"] >= 0)
        if numero == 7:
            try:
                calcular_compra_neta(100, -1)
                checks.append(False)
            except ValueError:
                checks.append(True)
        if numero == 8:
            export = forecast.to_csv(index=False).encode("utf-8")
            checks.append(export.startswith(b"ds,yhat,"))
        if numero == 9:
            checks.append(metrics["mae_ia"] >= 0 and metrics["mape_ia"] >= 0)
        if numero == 10:
            _, short_forecast, _ = ejecutar_pronostico(
                subset.rename(columns={"sales": "y", "date": "ds"}),
                horizonte_dias=14,
                usar_feriados_cl=True,
                usar_ciclo_minero=True,
                stock_actual=0,
            )
            checks.append(len(short_forecast) == 14 and len(forecast) == horizonte)

        estado = "Aprobado" if all(checks) else "Revisar"
        obtenido = (
            f"{source_mode}; horizonte={h}; MAE={metrics['mae_ia']:.2f}; "
            f"MAPE={metrics['mape_ia']:.2f}%; compra={metrics['compra_neta']}; "
            f"imputaciones={int(subset['sales_imputed'].sum())}"
        )
    except (ValueError, FileNotFoundError, KeyError, RuntimeError) as exc:
        estado, obtenido = "Revisar", f"Error controlado: {exc}"
    return {
        "Caso #": identificador,
        "Entrada": f"{bodega} | {producto} | {source_mode}",
        "Resultado esperado": esperado,
        "Resultado obtenido": obtenido,
        "Estado": estado,
    }
