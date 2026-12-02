# ES4 · Avance intermedio (20 puntos)

Prototipo inicial basado exclusivamente en la muestra proxy de desarrollo
`data/loa_avance_muestra.csv`, filtrada del `../train_loa.csv` original. Contiene
18.260 registros diarios de las dos bodegas y los cinco SKU clave, 2013–2017;
no representa ventas productivas ni incluye datos personales de clientes. El
archivo original se conserva intacto.

## Ejecución local

Desde esta carpeta:

```bash
python -m pip install -r requirements.txt
streamlit run app.py
```

El cargador usa primero `data/loa_avance_muestra.csv` y, si falta, recurre de
forma segura al `../train_loa.csv` raíz filtrando las dos bodegas y cinco SKU.
También se puede cargar un CSV propio con fecha, bodega, producto y cantidad vendida.
La ingesta simulada ERP y la batería final de 10 pruebas están planificadas para
`../es4_80pts_final/`.

En producción, la arquitectura híbrida no conecta la app web directamente a
las bases transaccionales locales de Antofagasta o Calama. Consume una
exportación diaria agregada estandarizada (`date`, `store`, `sku`, `sales`,
`stock`) depositada en almacenamiento versionado.
