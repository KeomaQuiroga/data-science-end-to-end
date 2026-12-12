# Semana 13, Sesión 2: Monitoreo en producción I: métricas de rendimiento

> Objetivo de la sesión: definir las métricas de monitoreo del modelo de tu proyecto en producción, distinguiendo métricas de sistema (latencia, disponibilidad) de métricas de modelo (desempeño).

**Lectura previa de esta sesión:** ["Machine learning model monitoring: Best practices"](https://www.datadoghq.com/blog/ml-model-monitoring-in-production-best-practices/), Datadog.

**Referencia de esta sesión:** *Designing Machine Learning Systems*, Cap. 8: Data Distribution Shifts and Monitoring.

## Requisitos antes de esta sesión

Nada nuevo que instalar. Los laboratorios de hoy son scripts. El Ejercicio 1 no necesita levantar uvicorn: `simular_noviembre.py` le manda las peticiones al servicio con `TestClient`, como las pruebas.

## Antes de empezar

A partir de la lectura previa:

**Según el artículo, ¿por qué no alcanza con vigilar la salud y el volumen de peticiones del servicio? ¿Qué hay que medir además?**

Un modelo puede estar sano, pero perder precisión en sus predicciones. Hay que medir:
- **Evaluación directa**: Comparar predicciones contra el ground truth real.
- **Métricas proxy:** Cambios en los datos (data drift) y en las predicciones (prediction drift).
- **Pipeline de datos:** Errores, valores faltantes o cambios inesperados.

**El artículo dice que la verdad (ground truth) a veces llega con demora, o no llega. ¿Qué propone medir mientras tanto?**

- **Data drift:** Que tanto cambian los datos de entrada con respecto al entrenamiento.
- **Prediction drift:** Si cambia la distribución de la salida del modelo.
- **Datos de entrada:** Fallos o cambios en el pipeline.

## Pregunta de apertura

Tu servicio responde en unos milisegundos, `/salud` dice que todo está bien, y cada tarifa dice qué versión la calculó. ¿Qué le pasa a un modelo que responde rápido pero cada vez peor? ¿Cómo te enterarías?

_(tu respuesta)_

## Ejercicio 1: la tarifa, instrumentada

**Carpeta:** [`starter/ejercicio1/`](./starter/ejercicio1/). Es el servicio de la tarifa con la versión 1 del modelo (la red de 64 neuronas), ahora con dos agregados. Un middleware (una función que corre alrededor de cada petición) mide cuánto tarda cada predicción y con qué código responde; `/metricas` resume esas mediciones. Y cada predicción queda guardada en `predicciones.jsonl`, con un identificador que la app guarda junto al viaje. [`simular_noviembre.py`](./starter/ejercicio1/simular_noviembre.py) manda al servicio los 1156 viajes de noviembre y escribe `cobros.csv`, lo que el sistema de cobros anotó al terminar cada viaje: el identificador de la predicción y la tarifa cobrada (no lo modifiques). [`desempeno.py`](./starter/ejercicio1/desempeno.py) une las dos cosas y calcula el error por semana. Los 4 `TODO`: medir la latencia, resumir las métricas, guardar cada predicción y calcular el error por semana.

Desde la carpeta del ejercicio, corre todo una vez antes de tocar nada:

```
python entrenar.py
python simular_noviembre.py
python desempeno.py
pytest -v
```

**Respuesta 1 (antes de los TODO: Los 1156 viajes recibieron su tarifa. ¿Qué dicen `/metricas` y `desempeno.py`? ¿Qué podrías afirmar sobre el servicio en noviembre?**

Métricas devuelve vacío `Metricas del sistema: {}` y desempeño termina sin predicciones `No hay predicciones.jsonl: el servicio no esta guardando sus predicciones.`. Se puede afirmar que el servicio devolvió una tarifa por viaje, pero no sabes cuanto tardó ni cuanto falló.

**Respuesta 2 (TODO 1 y 2): Antes de correr la simulación, ¿qué latencia p95 esperas, y cuántos errores de validación? ¿Esperas que la latencia cambie entre la primera y la última semana del mes?**

Se esperaba 3 errores y una latencia apróximada 10ms a 20ms en todas las semanas. Si se obtuvieron 3 errores y la latencia es de 13.18ms. 

**Respuesta 3 (TODO 3): El servicio devuelve `id_prediccion` y lo guarda en el registro. ¿Para qué lo necesita el sistema de cobros? ¿Qué pasaría si solo se guardaran la fecha y la tarifa estimada?**

Con solo fecha y tarifa la unión sería ambigua, un viaje hecho el mismo día y se pierde. Tampoco se sabe que versión del modelo lo hizo. Con `id_prediccion` se sabe cuando fue y por cual modelo con más precisión.

**Respuesta 4 (TODO 4): El MAE en prueba de la versión 1 fue 1.17. Antes de correr `desempeno.py`, ¿qué esperas para cada semana de noviembre?**

Se espera un MAE relativamente bajo en todas las semanas.

| **Semana** | **Viajes** | **MAE** | **Veces** |
|------------|------------|---------|-----------|
| 2026-11-02 | 291        | 1.18    | 1.01      |
| 2026-11-09 | 318        | 1.34    | 1.15      |
| 2026-11-16 | 308        | 4.29    | 3.67      |
| 2026-11-23 | 239        | 4.3     | 3.68      |

**Lo que mostró el monitoreo:**

- **Latencia:** p50 de 8.36ms y p95 de 14.73ms
- **Errores:** 3 errores
- **MAE:** En promedio un MAE 2.77

## Durante el ConcepTest

**Tu voto, antes de discutir en pareja** (A, B, C o D):

_(tu voto)_

**Tu razonamiento:**

_(tu respuesta)_

**Después de discutir en pareja, ¿cambiaste de voto? ¿Por qué?**

_(tu respuesta)_

## Ejercicio 2: el fraude, cuando la verdad tarda tres semanas

**Solo o en pareja. Carpeta:** [`starter/ejercicio2/`](./starter/ejercicio2/). El servicio de fraude guardó los 5874 pagos que evaluó en noviembre en [`predicciones_fraude.csv`](./starter/ejercicio2/predicciones_fraude.csv): la probabilidad, si mandó el pago a revisión y cuánto tardó. Un fraude se confirma cuando el titular de la tarjeta reclama el cobro, entre 2 y 21 días después; los confirmados están en [`contracargos.csv`](./starter/ejercicio2/contracargos.csv). Hoy es 14 de diciembre. [`monitoreo_fraude.py`](./starter/ejercicio2/monitoreo_fraude.py) arma el reporte del mes. Los pasos 1 a 3 tienen `TODO`: la latencia p95 por día, la tasa de alertas por semana y los fraudes confirmados hasta hoy. Los pasos 4 (el recall de las semanas cuyos fraudes ya se confirmaron) y 5 (las alertas) solo tienen un comentario. Resuelve y corre `python comprobar.py` hasta que los cinco pasos digan `OK`; después, `python monitoreo_fraude.py`.

**Respuesta 1: El reporte da tres tipos de alerta. ¿Cuáles son de sistema y cuáles de modelo? ¿El día de la latencia alta coincide con alguna semana de recall bajo?**

El reporte suelta
```
5874 pagos evaluados del 2026-11-02 al 2026-11-29

Latencia p95 por dia (ms), los cinco dias mas lentos:
dia
2026-11-10    78.2
2026-11-15     6.5
2026-11-28     6.3
2026-11-09     6.3
2026-11-07     6.3

Tasa de alertas por semana:
semana
2026-11-02    0.0706
2026-11-09    0.0685
2026-11-16    0.0503
2026-11-23    0.0456

Recall por semana madura, al 2026-12-14:
            fraudes  detectados  recall
semana                                 
2026-11-02       73          56   0.767
2026-11-09       72          53   0.736
2026-11-16       76          21   0.276

Alertas:
- Sistema: 2026-11-10 tuvo latencia p95 de 78.233ms
- Modelo: 2026-11-16 manda a revision 0.05 de los pagos
- Modelo: 2026-11-23 manda a revision 0.046 de los pagos
- Modelo: 2026-11-16 detecto 0.276 de los fraudes
```

La latencia es del sistema, la tasa es del modelo de forma indirecta, es decir, mira lo que decide. No coinciden, el 10 de noviembre cae en una semana con un recall normall, la semana del 16 tuvo un recall bajo y latencias normales. El servicio fue lento, pero no se equivoco el modelo.

**Respuesta 2: La tasa de alertas se puede calcular el mismo día; el recall, tres semanas después. ¿Qué semana mostró primero el problema la tasa de alertas, y cuándo lo confirmó el recall? ¿Por qué la tasa de alertas no alcanza para decir que el modelo empeoró?**

Se obtiene la "tasa de alertas por semana" y "recall por semana". El umbral es `0.75*0.0758=0.0569`. La tasa dio alerrta la semana del 16 con 0.0503 y la siguiente semana 0.0456; las 2 últimas con umbrales bajos. La tasa no alcanza porque mide los pagos que se mandan a revisión, no los que el sistema cataloga como fraude. Baja con menos intento de fraude.

**Respuesta 3: ¿Por qué el reporte no muestra el recall de la semana del 23 de noviembre, si ya hay fraudes confirmados de esa semana?**

Es porque `recall_por_semana` entra si `su dominga + 12 días <= hoy`, el domingo de la semana del 23 es el 29, y según la regla nos da que debe ser 20 de diciembre, que es posterior al 14 de diciembre. Un fraude puede tardar hasta 21 días en confirmarse.

**Si terminas antes: Cambia `HOY` a `"2026-11-30"` y vuelve a correr. ¿Qué semanas tienen recall? ¿Desde qué día el reporte puede mostrar la caída del recall de la semana del 16?**

Suelta:
```
5874 pagos evaluados del 2026-11-02 al 2026-11-29

Latencia p95 por dia (ms), los cinco dias mas lentos:
dia
2026-11-10    78.2
2026-11-15     6.5
2026-11-28     6.3
2026-11-09     6.3
2026-11-07     6.3

Tasa de alertas por semana:
semana
2026-11-02    0.0706
2026-11-09    0.0685
2026-11-16    0.0503
2026-11-23    0.0456

Recall por semana madura, al 2026-11-30:
            fraudes  detectados  recall
semana                                 
2026-11-02       73          56   0.767

Alertas:
- Sistema: 2026-11-10 tuvo latencia p95 de 78.233ms
- Modelo: 2026-11-16 manda a revision 0.05 de los pagos
- Modelo: 2026-11-23 manda a revision 0.046 de los pagos
```

Ahora la tabla "Recall por semana madura" muestra únicamente la primera semana, 73 fraudes, 56 detectados y recall de 0.767, es la única que cumple la semana madura, pues el cálculo nos da hasta el domingo 30 de noviembre.

## Ejercicio 3: el monitoreo de tu proyecto

Usa tu proyecto en [`psets/proyecto/`](../../psets/README.md) y el servicio de las dos sesiones anteriores. Esta vez no hay plantilla.

### Entregable 1: el servicio, instrumentado

- Un middleware que mida la latencia y el código de cada predicción, y una ruta `/metricas` con, al menos, la cantidad de peticiones, los errores de validación, los errores de servidor y la latencia p50 y p95.
- Cada predicción queda en un registro (un archivo JSONL en `monitoreo/`, por ejemplo) con su identificador, el momento, la versión del modelo, la entrada y la salida. Lo que haga falta para unirla después con la verdad tiene que estar en ese registro.
- Pruebas en `servicio/test_api.py` que comprueben que una predicción queda registrada y que `/metricas` separa los errores de validación de los de servidor, con un registro temporal (`tmp_path`).

### Entregable 2: `monitoreo/desempeno.py`

Une el registro con la verdad de tu proyecto y calcula la métrica de la Semana 11 por período (día o semana) y por versión. Si en tu proyecto la verdad no llega, o llega muy tarde, define una métrica que se pueda calcular antes y explica qué te dice y qué no.

### Entregable 3: `docs/monitoreo.md`

Una tabla con cada métrica que vigilas: si es de sistema o de modelo, de dónde sale, cuándo se conoce y con qué umbral alerta.

**¿Cuánto tarda en llegar la verdad en tu proyecto, y qué métrica te avisa mientras tanto?**

Hasta una semana, el pronostico del lunes se compara con las fechas cuando llega la entrega del sábado siguiente. La métrica que avisa es el desvío frente al naive.

**¿Qué falla de tu modelo no vería ninguna de tus métricas de sistema?**

Que responda rápido, pero con números malos. Si la entrega del sábado llega con los últimos días de una tienda en cero, la petición es válida y `/predecir` responde con 200, el modelo pronostica de menos toda la semana para esa tienda.

## Antes de la próxima sesión

**Lectura:** ["Data Drift vs. Concept Drift and Why Monitoring for Them is Important"](https://medium.com/whylabs/data-drift-vs-concept-drift-and-why-monitoring-for-them-is-important-a68c08b141f0), WhyLabs.

Desde el 16 de noviembre, el modelo de la tarifa se equivoca casi cuatro veces más que en prueba. Los viajes que recibe el servicio son del mismo tipo que los de octubre: las mismas zonas, las mismas distancias, las mismas horas. ¿Qué cambió, entonces? ¿Lo hubieras detectado mirando solo los viajes que llegan?

_(tu respuesta)_
