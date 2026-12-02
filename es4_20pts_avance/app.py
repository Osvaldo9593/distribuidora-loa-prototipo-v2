"""Interfaz web del avance ES4 de 20 puntos."""

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from data_loader import MAPA_BODEGAS, MAPA_PRODUCTOS, cargar_datos
from forecasting import ejecutar_pronostico

st.set_page_config(page_title="Distribuidora Loa · Avance ES4", page_icon="📦", layout="wide")
st.title("Pronóstico de demanda · Prototipo v2 — Avance intermedio")
st.caption(
    "Serie proxy de desarrollo (18.260 registros diarios, 2013–2017); no representa ventas "
    "productivas ni contiene datos personales. La ingesta ERP corporativa está planificada "
    "para el cierre final."
)

with st.sidebar:
    st.header("Configuración")
    archivo = st.file_uploader("CSV propio (opcional)", type=["csv"])
    bodega = st.selectbox("Bodega", list(MAPA_BODEGAS.values()))
    producto = st.selectbox("Producto", list(MAPA_PRODUCTOS.values()))
    horizonte = st.slider("Horizonte (días)", 7, 60, 30)
    stock = st.number_input("Stock actual (unidades)", min_value=0, value=120, step=10)
    feriados = st.checkbox("Feriados oficiales de Chile", value=True)

try:
    datos = cargar_datos(pd.read_csv(archivo) if archivo is not None else None)
    seleccion = datos[(datos["store"] == bodega) & (datos["sku"] == producto)]
    if seleccion.empty:
        st.warning("No hay filas para la combinación seleccionada; se usará la serie disponible.")
        seleccion = datos[["ds", "y"]]
    _, futuro, metricas = ejecutar_pronostico(
        seleccion[["ds", "y"]],
        horizonte_dias=horizonte,
        usar_feriados_cl=feriados,
        stock_actual=stock,
    )

    demanda = int(round(float(futuro["yhat"].sum())))
    compra = metricas["compra_neta"]
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Demanda proyectada", f"{demanda:,} u")
    c2.metric("Compra neta sugerida", f"{compra:,} u")
    c3.metric("MAE v2", f"{metricas['mae_ia']:.2f}")
    c4.metric("MAPE v2", f"{metricas['mape_ia']:.2f}%")

    fig = go.Figure()
    fig.add_trace(go.Scatter(x=futuro["ds"], y=futuro["yhat_upper"], line=dict(width=0), showlegend=False))
    fig.add_trace(
        go.Scatter(
            x=futuro["ds"], y=futuro["yhat_lower"], fill="tonexty", fillcolor="rgba(31,119,180,0.18)",
            line=dict(width=0), name="Banda de pronóstico",
        )
    )
    fig.add_trace(go.Scatter(x=futuro["ds"], y=futuro["yhat"], name="Demanda pronosticada"))
    fig.update_layout(title=f"{producto} · {bodega}", xaxis_title="Fecha", yaxis_title="Unidades/día")
    st.plotly_chart(fig, width="stretch")
    st.dataframe(futuro, width="stretch")
    st.download_button(
        "Descargar pronóstico CSV",
        futuro.to_csv(index=False).encode("utf-8"),
        file_name="pronostico_loa_avance.csv",
        mime="text/csv",
    )
except (FileNotFoundError, ValueError, KeyError) as exc:
    st.error(f"No fue posible preparar el pronóstico: {exc}")

with st.expander("Hoja de ruta y pruebas en curso"):
    st.markdown(
        "- Incorporar exportación diaria agregada desde el ERP corporativo.\n"
        "- Completar validación de escenarios de quiebre, inventario y feriados.\n"
        "- Afinar hiperparámetros y cerrar la batería de 10 casos en el hito final.\n\n"
        "En producción híbrida, la aplicación web no consulta directamente las bases "
        "transaccionales locales de Antofagasta o Calama: consume una exportación diaria "
        "agregada y versionada (`date`, `store`, `sku`, `sales`, `stock`)."
    )
