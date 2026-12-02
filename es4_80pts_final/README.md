# ES4 · Prototipo v2 final (80 puntos)

Versión de demostración con carga trazable, exportación ERP simulada, pronóstico,
recomendación de compra y batería de 10 casos.

## Origen y trazabilidad

`../train_loa.csv` es una serie proxy de pruebas adaptada de Store Item Demand
Forecasting Challenge. Aunque el archivo de origen es más amplio, el subconjunto
de las bodegas 1–2 y SKU 1–5 contiene exactamente 18.260 observaciones diarias
entre 2013 y 2017. Es exclusivamente para desarrollo: no es dato productivo,
no contiene datos personales y se conserva intacto.

`data/erp_loa_simulado.csv` es un archivo separado derivado del proxy e incluye
escenarios deterministas de quiebre y cobertura holgada. No es una exportación
del ERP real. En producción, la arquitectura híbrida no permite que la app web
consulte directamente la base transaccional local de Antofagasta o Calama. La
app consume una exportación diaria agregada y estandarizada (`date`, `store`,
`sku`, `sales`, `stock`) depositada en almacenamiento versionado. La conexión
corporativa y su automatización quedan fuera de esta simulación.
El cargador resuelve las ubicaciones de ambos CSV desde la carpeta del módulo,
por lo que no depende del directorio desde el que se inicia Streamlit.

## Ejecución local

Desde esta carpeta:

```bash
python -m pip install -r requirements.txt
streamlit run app.py
```

La exportación simulada se crea automáticamente si no existe. Para ejecutar la
batería en Python:

```bash
python -c "from test_runner import ejecutar_10_casos_prueba; print(ejecutar_10_casos_prueba())"
```

## Streamlit Community Cloud

1. Publicar el repositorio en GitHub con ambas carpetas y el CSV simulado.
2. Crear una app en Streamlit Community Cloud y elegir
   `es4_80pts_final/app.py` como archivo principal.
3. Configurar `es4_80pts_final/requirements.txt` como dependencias del proyecto
   (o copiar esas dependencias al manifiesto raíz si la plataforma exige ese
   formato).
4. Desplegar. El archivo proxy debe permanecer en la raíz y estar disponible
   junto al despliegue; no se requieren secretos ni acceso al ERP.

El prototipo utiliza supuestos operativos de referencia de 15% de quiebres y
8% de mermas mensuales como contexto de negocio, no como mediciones observadas
ni parámetros inferidos desde la serie proxy.
