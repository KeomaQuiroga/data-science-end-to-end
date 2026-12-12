# [Nombre de tu proyecto]

> Este es el README de tu proyecto: reemplaza cada sección entre corchetes a medida que avanzas. Escríbelo para alguien que clona tu fork sin haber estado en clase y necesita entender qué hace el proyecto y correrlo, no como una nota para ti.

[Un párrafo: qué problema de negocio resuelve, para quién, y qué predice el modelo. Sale de tu propuesta del PSet 1, que está completa en `docs/`.]

**Métrica de éxito:** [la métrica de negocio y el umbral de decisión del PSet 1]

## Datos

| Fuente | Qué contiene | Cómo se obtiene | Dónde queda |
|---|---|---|---|
| [nombre de la fuente] | [qué filas y columnas trae, desde qué fecha] | [la URL, la API o el procedimiento exacto] | `data/raw/[archivo]` |

Los datos no están en el repositorio. Para regenerarlos desde cero: [los comandos, en orden]. Se completa con el PSet 1.

## Cómo correr el pipeline de datos

[Los comandos, en orden y desde qué carpeta, para ir de la fuente al warehouse: levantar la infraestructura, construir la imagen, subir el flow a Kestra, limpiar, cargar y correr dbt. Cada paso dice qué archivo deja y dónde. Se completa con el PSet 2.]

## Cómo entrenar y evaluar el modelo

[Qué notebook corre cada etapa del modelado, en qué orden, y qué necesita levantado (MLflow). Se completa con el PSet 3.]

## Modelo final

[El modelo elegido, su `run_id` en MLflow y la métrica que lo sostiene. El razonamiento completo está en `docs/decision_modelo.md`. Se completa con el PSet 3.]

## Cómo correr el servicio

El servicio pronostica, para cada serie (producto × tienda), las unidades de cada uno de los 7 días siguientes. Todo se corre desde `psets/proyecto/`, después de generar `data/processed/proyecto_features.csv` con `python3 modelado/features_proyecto.py`.

```bash
# 1. Registrar el modelo en el MLflow local (mlflow.db + mlruns/) y elegir la versión de producción
python -m servicio.registrar_modelo                          # versión 1: Random Forest sin regularizar
python -m servicio.registrar_modelo --min_samples_leaf 200   # versión 2
python -m servicio.promover 1 "menor WAPE y menor costo en prueba"

# 2. Exportar la versión con alias produccion -> servicio/modelo.joblib + servicio/modelo_version.txt
python -m servicio.exportar_modelo

# 3. Referencia de la alerta de deriva -> servicio/referencia_deriva.json
python -m monitoreo.deriva_proyecto

# 4. Construir y levantar el contenedor (lleva el modelo adentro: no necesita MLflow)
docker build -f servicio/Dockerfile -t m5-pronostico .
docker run --rm -p 8000:8000 m5-pronostico
# Sin Docker: uvicorn servicio.api:app --port 8000
```
