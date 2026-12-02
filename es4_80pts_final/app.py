"""Aplicación de demostración y evaluación del prototipo ES4 final."""

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from data_loader import BODEGAS, PRODUCTOS, cargar_datos
from forecasting import ejecutar_pronostico
from test_runner import ejecutar_10_casos_prueba

st.set_page_config(page_title="Distribuidora Loa · ES4 Final", page_icon="📦", layout="wide")
st.title("Pronóstico de demanda y abastecimiento · Prototipo v2")
st.info(
    "Trazabilidad: la serie proxy (18.260 registros diarios, 2013–2017) es solo de pruebas; "
    "la exportación ERP es simulada. No se usan datos personales (Ley 21.719)."
)
st.caption(
    "Arquitectura híbrida: la app web no consulta las bases transaccionales del ERP local en "
    "Antofagasta/Calama; consume una exportación diaria agregada y versionada "
    "(`date`, `store`, `sku`, `sales`, `stock`)."
)
st.caption(
    "Supuestos operativos de referencia: 15% de quiebres y 8% de mermas mensuales; "
    "son contexto de negocio, no métricas observadas en los datos proxy."
)

with st.sidebar:
    st.header("Configuración")
    source_label = st.selectbox("Fuente", ["Exportación ERP Simulada", "Serie Proxy 18.260 reg."])
    source_mode = "erp_simulado" if source_label.startswith("Exportación") else "proxy_csv"
    bodega = st.selectbox("Bodega", list(BODEGAS))
    producto = st.selectbox("SKU", list(PRODUCTOS))
    horizonte = st.slider("Horizonte (días)", 7, 60, 30)
    stock = st.number_input("Stock actual (unidades)", min_value=0, value=120, step=10)
    feriados = st.checkbox("Feriados oficiales de Chile", value=True)
    ciclo = st.checkbox("Ciclo quincenal / turnos mineros", value=True)
    imputar = st.checkbox("Imputar quiebres observados", value=True)
    changepoint = st.select_slider(
        "Sensibilidad de tendencia",
        options=[0.01, 0.05, 0.1, 0.3],
        value=0.05,
    )

tab_forecast, tab_tests = st.tabs(["Pronóstico y Compra Neta", "Evidencia de Pruebas · 10 Casos"])

with tab_forecast:
    try:
        data = cargar_datos(source_mode=source_mode, imputar=imputar)
        subset = data[(data["store"] == bodega) & (data["sku"] == producto)]
        if subset.empty:
            raise ValueError("No hay observaciones para la bodega y SKU seleccionados.")
        with st.spinner("Entrenando Prophet y calculando evaluación..."):
            serie, forecast, metrics = ejecutar_pronostico(
                subset.rename(columns={"date": "ds", "sales": "y"}),
                horizonte_dias=horizonte,
                usar_feriados_cl=feriados,
                usar_ciclo_minero=ciclo,
                changepoint_prior_scale=changepoint,
                imputar_quiebres=imputar,
                stock_actual=stock,
            )
        st.caption(f"Fuente: {source_label} · Registros utilizados: {len(serie):,}")
        kpis = st.columns(5)
        kpis[0].metric("Demanda proyectada", f"{metrics['demanda_base']:,} u")
        kpis[1].metric("Compra neta", f"{metrics['compra_neta']:,} u")
        kpis[2].metric("Compra anti-merma", f"{metrics['compra_anti_merma']:,} u")
        kpis[3].metric("Compra anti-quiebre", f"{metrics['compra_anti_quiebre']:,} u")
        kpis[4].metric("MAPE v2", f"{metrics['mape_ia']:.2f}%")
        st.write(
            f"**Comparativa validación:** Manual — MAE {metrics['mae_manual']:.2f}, "
            f"MAPE {metrics['mape_manual']:.2f}% · v2 — MAE {metrics['mae_ia']:.2f}, "
            f"MAPE {metrics['mape_ia']:.2f}%."
        )

        fig = go.Figure()
        fig.add_trace(go.Scatter(x=forecast["ds"], y=forecast["yhat_upper"], line=dict(width=0), showlegend=False))
        fig.add_trace(
            go.Scatter(
                x=forecast["ds"], y=forecast["yhat_lower"], fill="tonexty",
                fillcolor="rgba(31,119,180,0.18)", line=dict(width=0), name="Intervalo de confianza",
            )
        )
        fig.add_trace(go.Scatter(x=forecast["ds"], y=forecast["yhat"], name="Pronóstico v2"))
        fig.update_layout(title=f"{producto} · {bodega}", xaxis_title="Fecha", yaxis_title="Unidades/día")
        st.plotly_chart(fig, width="stretch")
        st.subheader("Pronóstico diario")
        st.dataframe(
            forecast,
            column_order=["ds", "yhat", "yhat_lower", "yhat_upper"],
            column_config={
                "ds": st.column_config.DatetimeColumn("Fecha", format="YYYY-MM-DD"),
                "yhat": st.column_config.NumberColumn("Pronóstico", format="%.2f"),
                "yhat_lower": st.column_config.NumberColumn("Banda inferior", format="%.2f"),
                "yhat_upper": st.column_config.NumberColumn("Banda superior", format="%.2f"),
            },
            hide_index=True,
            width="stretch",
            alt="Pronóstico diario de demanda con bandas inferior y superior",
        )
        st.download_button(
            "Descargar pronóstico CSV",
            forecast.to_csv(index=False).encode("utf-8"),
            file_name=f"pronostico_{source_mode}_{horizonte}d.csv",
            mime="text/csv",
        )
    except (FileNotFoundError, ValueError, KeyError, RuntimeError) as exc:
        st.error(f"No fue posible generar el pronóstico: {exc}")

with tab_tests:
    st.subheader("Batería de aceptación CP-01 a CP-10")
    st.caption("Cinco SKU por bodega; combina exportación ERP simulada y serie proxy.")
    if st.button("Ejecutar 10 casos", type="primary"):
        with st.spinner("Ejecutando pruebas de datos, pronóstico, métricas y exportación..."):
            evidence = ejecutar_10_casos_prueba(horizonte_dias=30)
        approved = int(evidence["Estado"].eq("Aprobado").sum())
        st.metric("Casos aprobados", f"{approved}/10")
        observed_mape = pd.to_numeric(
            evidence["Resultado obtenido"].str.extract(r"MAPE=([0-9.]+)%")[0],
            errors="coerce",
        ).dropna()
        if not observed_mape.empty:
            st.caption(
                f"Rango de MAPE observado: {observed_mape.min():.2f}%–"
                f"{observed_mape.max():.2f}%."
            )
        st.caption(
            "Los casos con stock holgado validan que la compra neta sea 0; CP-06 usa "
            "stock cero para comprobar una compra positiva. Despliega cada caso para "
            "leer sus resultados completos."
        )
        st.dataframe(
            evidence[["Caso #", "Entrada", "Estado"]],
            column_config={
                "Caso #": st.column_config.TextColumn(width="small", pinned=True),
                "Entrada": st.column_config.TextColumn(width="large"),
                "Estado": st.column_config.TextColumn(width="small"),
            },
            hide_index=True,
            width="stretch",
            alt="Resumen de estado de los diez casos de aceptación",
        )
        for _, case in evidence.iterrows():
            with st.expander(f"{case['Caso #']} · {case['Estado']}"):
                st.markdown(f"**Entrada:** {case['Entrada']}")
                st.markdown("**Resultado esperado**")
                st.write(case["Resultado esperado"])
                st.markdown("**Resultado obtenido**")
                st.write(case["Resultado obtenido"])
        st.download_button(
            "Descargar evidencia CSV",
            evidence.to_csv(index=False).encode("utf-8"),
            file_name="evidencia_10_casos_es4.csv",
            mime="text/csv",
        )
