import numpy as np
import pandas as pd

from data_loader import MAPA_BODEGAS, MAPA_PRODUCTOS
from forecasting import ejecutar_pronostico


def ejecutar_10_casos_prueba(df_base: pd.DataFrame, horizonte_dias: int = 30) -> pd.DataFrame:
    casos = []
    idx = 1

    for b_nombre in MAPA_BODEGAS.values():
        for p_nombre in MAPA_PRODUCTOS.values():
            sub_c = df_base[(df_base["Bodega"] == b_nombre) & (df_base["Producto"] == p_nombre)]
            s_c = sub_c[["Fecha", "Cantidad_Vendida"]].rename(columns={"Fecha": "ds", "Cantidad_Vendida": "y"})

            _, fut_c, met_c = ejecutar_pronostico(
                s_c,
                horizonte_dias=horizonte_dias,
                usar_feriados_cl=True,
                usar_ciclo_minero=True,
                changepoint_prior=0.05,
                imputar_quiebres=True,
            )
            demanda_est = int(np.ceil(fut_c["yhat"].sum()))
            aprobado = (met_c["mape_ia"] < met_c["mape_manual"]) and (demanda_est > 0)

            casos.append(
                {
                    "Caso": f"CP-{idx:02d}",
                    "Entrada": f"{b_nombre} | {p_nombre} | {horizonte_dias}d",
                    "Resultado Esperado": "MAPE v2 < Manual y demanda > 0",
                    "Resultado Obtenido": f"Demanda: {demanda_est:,} u | MAPE: {met_c['mape_ia']:.2f}% (vs {met_c['mape_manual']:.2f}%)",
                    "Estado": "Aprobado ✅" if aprobado else "Revisar ⚠️",
                }
            )
            idx += 1

    return pd.DataFrame(casos)