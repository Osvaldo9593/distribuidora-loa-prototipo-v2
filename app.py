import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from data_loader import (
    MAPA_BODEGAS,
    MAPA_PRODUCTOS,
    descargar_y_mapear_dataset,
    extraer_serie_custom,
)
from forecasting import ejecutar_pronostico
from test_runner import ejecutar_10_casos_prueba

st.set_page_config(
    page_title="Prototipo v2 · Pronóstico Distribuidora Loa",
    page_icon="📦",
    layout="wide",
)


@st.cache_data(show_spinner="Cargando dataset de Distribuidora Loa desde Drive...")
def get_dataset_base() -> pd.DataFrame:
    return descargar_y_mapear_dataset()


st.sidebar.title("⚙️ Configuración · Prototipo v2")
st.sidebar.caption("Distribuidora de Alimentos Loa (Antofagasta / Calama)")

df_base = get_dataset_base()
archivo_subido = st.sidebar.file_uploader("Subir CSV propio (opcional)", type=["csv"])

if archivo_subido is not None:
    df_custom = pd.read_csv(archivo_subido)
    st.sidebar.success("CSV personalizado cargado.")
    bodegas_disp = sorted(df_custom["Bodega"].unique()) if "Bodega" in df_custom.columns else ["Bodega General"]
    productos_disp = sorted(df_custom["Producto"].unique()) if "Producto" in df_custom.columns else ["SKU 1"]
    bodega_sel = st.sidebar.selectbox("Bodega", bodegas_disp)
    producto_sel = st.sidebar.selectbox("Producto", productos_disp)
    serie_actual = extraer_serie_custom(df_custom, bodega_sel, producto_sel)
else:
    bodega_sel = st.sidebar.selectbox("Bodega", list(MAPA_BODEGAS.values()))
    producto_sel = st.sidebar.selectbox("Producto", list(MAPA_PRODUCTOS.values()))
    sub = df_base[(df_base["Bodega"] == bodega_sel) & (df_base["Producto"] == producto_sel)]
    serie_actual = sub[["Fecha", "Cantidad_Vendida"]].rename(columns={"Fecha": "ds", "Cantidad_Vendida": "y"})

horizonte = st.sidebar.slider("Horizonte de pronóstico (días)", min_value=7, max_value=60, value=30)
stock_actual = st.sidebar.number_input("Stock actual en bodega (unidades)", min_value=0, max_value=100000, value=120, step=10)

st.sidebar.markdown("---")
st.sidebar.subheader("Mejoras del Modelo (v2)")
usar_feriados = st.sidebar.checkbox("Feriados de Chile (Prophet CL)", value=True)
usar_ciclo = st.sidebar.checkbox("Ciclo quincenal / minero", value=True)
imputar_quiebres = st.sidebar.checkbox("Imputar días con quiebre / nulos", value=True)
changepoint = st.sidebar.select_slider(
    "Sensibilidad de tendencia (changepoint_prior_scale)",
    options=[0.01, 0.05, 0.1, 0.3],
    value=0.05,
)

st.title("📦 Pronóstico de Demanda y Abastecimiento — Prototipo v2")
st.markdown(f"**Bodega:** {bodega_sel} · **Producto:** {producto_sel} · **Horizonte:** {horizonte} días")

tab1, tab2 = st.tabs(["📊 Pronóstico y Orden de Compra", "🧪 Evidencia de Pruebas (10 Casos)"])

with tab1:
    with st.spinner("Entrenando modelo Prophet y calculando métricas..."):
        df_prep, pred_futura, metricas = ejecutar_pronostico(
            serie_actual,
            horizonte_dias=horizonte,
            usar_feriados_cl=usar_feriados,
            usar_ciclo_minero=usar_ciclo,
            changepoint_prior=changepoint,
            imputar_quiebres=imputar_quiebres,
        )

    demanda_base = int(np.ceil(pred_futura["yhat"].sum()))
    lim_anti_merma = int(np.ceil(pred_futura["yhat_lower"].sum()))
    lim_anti_quiebre = int(np.ceil(pred_futura["yhat_upper"].sum()))
    compra_neta = max(0, demanda_base - int(stock_actual))

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Demanda Proyectada", f"{demanda_base:,} u")
    c2.metric("Compra Neta Sugerida", f"{compra_neta:,} u", delta=f"Stock actual: {stock_actual:,} u")
    c3.metric("Banda Anti-Merma / Anti-Quiebre", f"{lim_anti_merma:,} – {lim_anti_quiebre:,} u")
    c4.metric(
        "MAPE Validación (v2)",
        f"{metricas['mape_ia']:.2f}%",
        delta=f"Manual: {metricas['mape_manual']:.2f}% (Meta ≤ 15%)",
        delta_color="inverse",
    )

    ultimos_90 = df_prep.tail(90)
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=ultimos_90["ds"], y=ultimos_90["y"], mode="lines", name="Ventas reales (últimos 90 días)"))
    fig.add_trace(go.Scatter(x=pred_futura["ds"], y=pred_futura["yhat"], mode="lines", name=f"Pronóstico v2 ({horizonte} días)"))
    fig.add_trace(
        go.Scatter(
            x=list(pred_futura["ds"]) + list(pred_futura["ds"])[::-1],
            y=list(pred_futura["yhat_upper"]) + list(pred_futura["yhat_lower"])[::-1],
            fill="toself",
            name="Banda de confianza (anti-merma / anti-quiebre)",
            line=dict(width=0),
            opacity=0.2,
        )
    )
    fig.update_layout(
        title=f"Proyección de Demanda — {producto_sel} ({bodega_sel})",
        xaxis_title="Fecha",
        yaxis_title="Unidades / día",
        hovermode="x unified",
    )
    st.plotly_chart(fig, use_container_width=True)

    tabla_export = pred_futura.rename(
        columns={
            "ds": "Fecha",
            "yhat": "Demanda_Esperada",
            "yhat_lower": "Min_Anti_Merma",
            "yhat_upper": "Max_Anti_Quiebre",
        }
    ).copy()
    tabla_export["Fecha"] = tabla_export["Fecha"].dt.strftime("%Y-%m-%d")
    tabla_export[["Demanda_Esperada", "Min_Anti_Merma", "Max_Anti_Quiebre"]] = tabla_export[
        ["Demanda_Esperada", "Min_Anti_Merma", "Max_Anti_Quiebre"]
    ].round(1)

    st.dataframe(tabla_export, use_container_width=True)
    st.download_button(
        label="⬇️ Descargar Orden de Compra (CSV)",
        data=tabla_export.to_csv(index=False).encode("utf-8"),
        file_name=f"orden_compra_{bodega_sel.replace(' ', '_').lower()}_{horizonte}d.csv",
        mime="text/csv",
    )

with tab2:
    st.subheader("Evidencia de Pruebas — 10 Casos (2 Bodegas × 5 Productos)")
    if st.button("▶️ Ejecutar batería de 10 casos de prueba"):
        with st.spinner("Evaluando los 10 casos de prueba..."):
            df_pruebas = ejecutar_10_casos_prueba(df_base, horizonte_dias=horizonte)
        st.dataframe(df_pruebas, use_container_width=True)
        st.download_button(
            label="⬇️ Exportar 10 Casos de Prueba (CSV)",
            data=df_pruebas.to_csv(index=False).encode("utf-8"),
            file_name="evidencia_10_casos_prototipo_v2.csv",
            mime="text/csv",
        )