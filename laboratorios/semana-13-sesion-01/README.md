# Semana 13, Sesión 1: Despliegue en producción: versionado y registro de modelos

> Objetivo de la sesión: versionar y registrar el modelo desplegado de tu proyecto, explicando qué problema resuelve un registro de modelos frente a sobrescribir el mismo archivo cada vez que se reentrena.

**Lectura previa de esta sesión:** ["What Is Model Governance?"](https://www.ibm.com/think/topics/model-governance), IBM.

**Referencia de esta sesión:** *Designing Machine Learning Systems*, Cap. 10: Infrastructure and Tooling for MLOps.

## Requisitos antes de esta sesión

Nada nuevo que instalar. El registro de modelos es parte del mismo servidor de MLflow que usas desde la Semana 11: se levanta solo al iniciar el Codespace, en el puerto 5050 (si no responde, `bash .devcontainer/mlflow-server.sh`). Los scripts lo encuentran por la variable `MLFLOW_TRACKING_URI`. Los laboratorios de hoy son scripts.

## Antes de empezar

**A partir de la lectura previa:**

**Según el artículo, ¿qué es la gobernanza de modelos, y qué componentes la forman?**

Proceso integral de establecer, aplicar y mantener controles sobre los modelos.
- **Desarrollo y documentación:** Objetivo, datos, supuestos y entrenamiento.
- **Inventario de modelos:** Registro central de los modelos.
- **Validación y back-testing:** Pruebas independientes, sensibilidad, sesgo, sobreajuste y robustez.
- **Despliegue y monitoreo:** Observabilidad, métricas y detección de drift.
- **Roles y responsabilidades:** Funciones y comunicación.

**El artículo pide un inventario central de modelos. ¿Qué datos tendría que tener ese inventario sobre cada modelo, y para qué los necesita alguien que no lo entrenó?**

- Propósito y caso de uso
- Propiedad
- Metodología
- Ciclo de vida

Los necesita para: 
- Evaluar riesgos, verificar operabilidad y cumplir normas.
- Saber quien responde por los fallos y/o retirada del modelo.
- Entender rápido que hace el modelo y en que fase está sin depender del autor original.

## Pregunta de apertura

La sesión pasada, tu servicio cargaba `modelo.joblib`. Si la semana que viene reentrenas y vuelves a exportar, el archivo se reemplaza. Si mañana un usuario reclama por una predicción de hoy, ¿cómo sabrías qué modelo la produjo? ¿Y cómo volverías al modelo anterior si el nuevo resulta peor?

_(tu respuesta)_

## Ejercicio 1: la tarifa, con registro

Carpeta: [`starter/ejercicio1/`](./starter/ejercicio1/). Es el servicio de la tarifa de la sesión pasada, ahora con el modelo en el registro de MLflow en vez de un archivo. [`registrar_modelo.py`](./starter/ejercicio1/registrar_modelo.py) entrena la red neuronal con el número de neuronas que le pases y la registra como una versión nueva del modelo `tarifa-taxis`. [`promover.py`](./starter/ejercicio1/promover.py) pone el alias `produccion` en la versión que le pases. [`versiones.py`](./starter/ejercicio1/versiones.py) lista las versiones con su error y sus alias (no lo modifiques). [`servicio.py`](./starter/ejercicio1/servicio.py) carga la versión que tiene el alias `produccion`. Los 4 `TODO`: registrar, promover, cargar desde el registro y responder qué versión calculó cada tarifa.

Desde la carpeta del ejercicio, corre todo una vez antes de tocar nada:

```
python registrar_modelo.py 64
python versiones.py
python promover.py 1
pytest -v
```

**Respuesta 1 (antes de los TODO):** `registrar_modelo.py` dice `Version None`, `versiones.py` no imprime nada y `promover.py` termina con un error. ¿Qué dice el error, y qué te dice sobre lo que hay en el registro?

El error es `RESOURCE_DOES_NOT_EXIST`, el registro está vacío y no existe modelo `tarifa-taxis`, por lo tanto no hay una versión a la que ponerle alías. 

**Respuesta 2 (TODO 1):** registra dos versiones, una con 64 neuronas y otra con 8. Antes de correr `versiones.py`, ¿cuántas versiones esperas ver, y qué pasó con la primera cuando registraste la segunda?

Espero ver 2 versiones, y salieron:
```
Version 1: red de 64 neuronas, MAE 1.1695, alias: -
Version 2: red de 8 neuronas, MAE 1.1877, alias: -
```
Ambas versiones tienen su número de neurones, su número y su MAE, pero ninguna tiene un alias definido. Esto es porque las registramos, aún no las ponemos en producción.

**Respuesta 3 (TODO 2 y 3): Pon `produccion` en la versión 2 y levanta el servicio (`uvicorn servicio:app --port 8000`). ¿Qué versión dice `/salud`? Ahora mueve el alias a la versión 1 sin reiniciar uvicorn: ¿qué versión responde el servicio? ¿Y después de reiniciarlo?**

Salud dice `{"estado":"ok","modelo_cargado":true,"version_modelo":"2"}`. Al poner sin reiniciar responde lo mismo, con la misma tarifa. El servicio busca el alias en lugar del nombre, lo hace una vez. Tras reuniciar responde con `{"estado":"ok","modelo_cargado":true,"version_modelo":"1"}`. 

**Respuesta 4 (TODO 4): Las pruebas usan un modelo de prueba y una versión inventada, `"7"`, sin servidor de MLflow. ¿Qué prueba falla antes del `TODO 4`, y qué comprueba que el `/salud` no comprobaba?**

Falla `test_cada_predcicion_dice_que_version()`, `/salud` solo dice versión cargada en el proceso (aún pasa la prueba). La otra prueba comprueba que cada predicción lleve la versión que la calculó. 

**Lo que respondió el servicio:**

```
{"tarifa_estimada":70.07,"version_modelo":"1"}
{"tarifa_estimada":69.98,"version_modelo":"2"}
```

## Durante el ConcepTest

**Tu voto, antes de discutir en pareja** (A, B, C o D):

_(tu voto)_

**Tu razonamiento:**

_(tu respuesta)_

**Después de discutir en pareja, ¿cambiaste de voto? ¿Por qué?**

_(tu respuesta)_

## Ejercicio 2: el ciclo de vida del modelo de fraude

**Solo o en pareja. Carpeta:** [`starter/ejercicio2/`](./starter/ejercicio2/). El equipo de fraude entrena modelos candidatos cada tanto, y quiere una regla: una versión llega a `produccion` solo si detecta más fraudes (mayor recall al umbral de 0.10) que la que está ahí. [`ciclo_fraude.py`](./starter/ejercicio2/ciclo_fraude.py) entrena tres candidatos, registra cada uno y decide si lo promueve. Los pasos 1 a 3 tienen `TODO`: registrar una versión con sus métricas, leer la métrica de una versión y averiguar qué versión está en producción. Los pasos 4 (decidir y mover el alias) y 5 (etiquetar la versión con el resultado) solo tienen un comentario. Resuelve y corre `python comprobar.py` hasta que los cinco pasos digan `OK`; después, `python ciclo_fraude.py`.

**Respuesta 1: ¿Qué versión quedó en producción, y por qué no la última que se registró?**

Quedaron 3 versiones:

| **Version** | **Modelo**           | **Recall** | **Precision** | **Promovida** |
|-------------|----------------------|------------|---------------|---------------|
| 1           | logistic             | 0.644      | 0.304         | Falso         |
| 2           | gradient-boosting    | 0.661      | 0.429         | Falso         |
| 3           | regularized logistic | 0.102      | 0.667         | Falso         |

**Respuesta 2: la regresión logística muy regularizada tiene la mayor precisión de las tres. ¿Por qué la regla la rechazó? ¿Qué tendría que cambiar en la regla si la empresa decide que las falsas alarmas cuestan más que los fraudes no detectados?**
 
 La regla mira el recall, la precisión no entra en la decisión de elección. Muy pocos pagos superan el umbral de 0.10. Si las falsas alarmas cuestan más que los fraudes no detectados, habría que cambiar la regla:
 - **Métrica:** Comparar con precisión o el mejor costo esperado.
 - **Recall:** Se necesita un recall mínimo o que el costo baje.
 - **Umbral:** El umbral 0.10 para detectar varios fraudes, si las falsas alarmas pesan hay que subirlo.

**Respuesta 3: Abre el modelo `fraude-pagos` en la interfaz de MLflow (puerto 5050, pestaña **Models**). Si dentro de un mes alguien pregunta por qué la versión 3 nunca llegó a producción, ¿dónde está la respuesta?**

Está en `Models/fraude-pagos/Version 2/Soruce Run/Overview`, tiene un recall de 0.101 y una precision de 0.666, perdió contra 0.661.

**Si terminas antes: Vuelve a correr `python ciclo_fraude.py`. ¿Cuántas versiones hay ahora, y cuál está en producción? ¿Es lo que esperabas?**

Ahora hay 6 versiones del modelo, pero solo version 5 en producción (equivalente a la antigua versión 2).

## Ejercicio 3: el registro de tu proyecto

Usa tu proyecto en [`psets/proyecto/`](../../psets/README.md) y el servicio que construiste la sesión pasada. Esta vez no hay plantilla.

### Entregable 1: el modelo, en el registro

- `servicio/registrar_modelo.py`: entrena tu modelo final, guarda su métrica principal en la corrida y lo registra como una versión nueva de un modelo con el nombre de tu proyecto. Cada vez que lo corres crea una versión; ninguna reemplaza a otra.
- `servicio/promover.py`: pone el alias `produccion` en la versión que le pases.
- Al menos dos versiones registradas (por ejemplo, con dos valores de un hiperparámetro), y una de ellas con el alias `produccion`.

Corre los scripts desde `psets/proyecto/` como módulos (`python -m servicio.registrar_modelo`), para que encuentren `modelado/`.

### Entregable 2: el servicio sabe qué versión sirve

- El script que exportaba el modelo (Semana 12) ahora exporta la versión con el alias `produccion`, y guarda su número junto al modelo (por ejemplo, en `servicio/modelo_version.txt`). La imagen lleva los dos archivos adentro: el contenedor no necesita llegar al servidor de MLflow.
- `/salud` y cada predicción responden `version_modelo`.
- Una prueba en `servicio/test_api.py` que compruebe que la predicción incluye la versión, con un modelo de prueba y una versión inventada.

### Entregable 3: `docs/despliegue.md`

Agrega la sección **Versionado y registro**: cómo se llama tu modelo en el registro, qué versión está en producción y con qué métrica, con qué criterio se mueve el alias, y los pasos para volver a la versión anterior.

**¿Con qué criterio decides que una versión nueva de tu modelo pasa a producción? ¿Quién lo decide en tu proyecto, y dónde queda registrada la decisión?**

Con la misma semana de prueba, la versión nueva tiene menor WAPE y costo relativo. Lo propone quien entrena y aprueba quien planifica el inventario. Queda en registro el alias que apunta a la version elegida y `promover.py` le escribe el tag con usuario, fecha y motivo.

**Si tu servicio corre en un contenedor sin acceso al servidor de MLflow, ¿cómo sabe qué versión está sirviendo?**

Porque la versión viaja con el modelo, `exportar_modelo.py` resuelve el alias al construir la imagen y la guarda en `modelo.joblib` y su versión (imagen lleva ambos). Mover el alias en MLflow no cambia el contenedor ya que corre hay exportar y reconstruir.

## Antes de la próxima sesión

**Lectura:** ["Machine learning model monitoring: Best practices"](https://www.datadoghq.com/blog/ml-model-monitoring-in-production-best-practices/), Datadog.

Tu servicio responde en unos milisegundos, `/salud` dice que todo está bien, y cada tarifa dice qué versión la calculó. ¿Qué le pasa a un modelo que responde rápido pero cada vez peor? ¿Cómo te enterarías?

_(tu respuesta)_
