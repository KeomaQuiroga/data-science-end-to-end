# Semana 15, Sesión 1: Ética operativa y criterios de retirada de modelos

> Objetivo de la sesión: argumentar bajo qué criterios operativos y éticos el modelo de tu proyecto, u otro caso real discutido en clase, debería ajustarse o retirarse de producción.

**Lectura previa de esta sesión:** ["AI Model Lifecycle Management: From Development to Decommissioning"](https://blog.cognitiveview.com/ai-model-lifecycle-management-from-development-to-decommissioning/), CognitiveView.

**Referencia de esta sesión:** *Designing Machine Learning Systems*, Cap. 11: The Human Side of Machine Learning.

## Requisitos antes de esta sesión

Nada nuevo que instalar. Los dos ejercicios usan los datos de noviembre de la Semana 13: los viajes con la tarifa estimada y la cobrada, y los pagos con sus contracargos.

## Antes de empezar

**A partir de la lectura previa:**

**¿En qué fases divide el artículo la vida de un modelo? ¿Qué dice sobre cuándo hay que retirarlo y qué hay que hacer al retirarlo?**

- **Desarrollo y entrenamiento:** Diseño, recolección y procesamiento de datos. Por parte del modelo es la selección y primeras pruebas.
- **Evaluación y pruebas:** Benchmarkings de rendimientos y pruebas de explicabilidad.
- **Mantenimiento:** Detectar drift (de datos o conceptual), reentrenar en caso de que alguna métrica baje drásticamente.
- **Retiro:** Salida del modelo cuando ya no rinde lo suficiente.

**El artículo dice que un modelo se retira cuando queda obsoleto o deja de cumplir una norma. ¿Alcanza eso para decidir, un lunes cualquiera, si el modelo de tu proyecto se apaga?**

Un modelo se debe retirar cuando deja de cumplir con los requisitos ya sea de métricos u objetivos de negocio. Se debe documentar los motivas y confirmar su retiro y/o reemplazo. No basta un lunes cualquiera decir "El modelo está obsoleto, apaguenlo", se necesitan datos reales que demuestre el bajo rendimiento del modelo. Adicionalmente se necesita un reemplazo.

## Pregunta de apertura

**La sesión pasada te pregunté bajo qué condición apagarías el modelo de tu proyecto, y quién tendría que enterarse. Escribe tu respuesta de entonces, o la de hoy si cambió.**

Se apagaría si ya no cumple con las métricas u objetivos de negocio, y su uso es más perjudicial que no tenerlo. Es necesario que se enteren las personas que utilizan el modelo y los gerentes.

## Ejercicio 1: el criterio de la tarifa, en código

**Carpeta:** [`starter/ejercicio1/`](./starter/ejercicio1/). [`tarifas_noviembre.csv`](./starter/ejercicio1/tarifas_noviembre.csv) son los mismos 1156 viajes de la sesión pasada. [`criterio_retirada.py`](./starter/ejercicio1/criterio_retirada.py) aplica, semana por semana, un criterio escrito en las constantes del principio: cuándo se reentrena el modelo, cuándo se apaga y qué zonas hay que revisar. Los 4 `TODO`: el ajuste, el retiro, las zonas y la decisión.

```
python criterio_retirada.py
```

**Respuesta 1 (TODO 1 y 2): El 47% de los pasajeros pagó más de 20% sobre lo estimado en la semana del 16 de noviembre. ¿Apagarías el modelo esa misma semana, o esperarías a la siguiente? ¿Qué pierdes en cada caso?**

Si apago el modelo decido solo con los datos de una semana. Si espero acepto que el modelo tiene un problema y los clientes continuarían pagando demás.

**Respuesta 2 (TODO 3): Antes del aumento del 16 de noviembre, el modelo parecía funcionar: solo 4.4% de los pasajeros pagaba más de 20% sobre lo estimado. ¿Crees que eso vale igual para todas las zonas de origen? ¿Cuál esperas que esté peor, y por qué?**

Se espera que no valga igual para todos, ese promedio puede esconder una zona que funcione mal o una zona que funcione demasiado bien. En este caso vemos que con viajes de origen en Harlem pagan un 10% más, son pocos viajes.

**Respuesta 3 (TODO 4): La tabla final dice `ajustar` en la semana del 16 y `retirar` en la del 23. ¿Qué tiene que pasar el día que el script dice `retirar`? ¿Qué ve el pasajero en la app a partir de ese momento?**

Para que el script diga `retirar` ese día el servicio deja de responder. Se debe avisar a operaciones y a quien atiende a los pasajeros, además de registar qué versión se apagó, cuándo y por qué. En ese momento el pasajero ya no vería una tarifa estimada por el modelo, el reemeplazo sería un valor indicado por el taxímetro, exceptuando si es un viaje de tarifa fija.

## Durante el ConcepTest

**Tu voto, antes de discutir en pareja** (A, B, C o D):

_(tu voto)_

**Tu razonamiento:**

_(tu respuesta)_

**Después de discutir en pareja, ¿cambiaste de voto? ¿Por qué?**

_(tu respuesta)_

## Ejercicio 2: el criterio del fraude

**Solo o en pareja. Carpeta:** [`starter/ejercicio2/`](./starter/ejercicio2/). Los pagos de noviembre de la Semana 13, con un archivo nuevo, [`tarjetas.csv`](./starter/ejercicio2/tarjetas.csv), que dice si cada tarjeta es nacional o extranjera. Hoy es 14 de diciembre. [`criterio_fraude.py`](./starter/ejercicio2/criterio_fraude.py) tiene los mismos pasos del Ejercicio 1, con el recall en vez del MAE, el costo semanal de la Semana 14 en vez de los pasajeros que pagan de más, y el origen de la tarjeta en vez de la zona. Los pasos 1 a 3 tienen `TODO`. Los pasos 4 (la decisión) y 5 (nuevo: las semanas que todavía no se pueden juzgar) solo tienen un comentario. Resuelve y corre `python comprobar.py` hasta que los cinco pasos digan `OK`; después, `python criterio_fraude.py`.

**Respuesta 1: ¿qué decisión te dio la semana del 23 de noviembre? ¿Por qué el script no la juzga todavía, si su recall ya está calculado?**

La semana del 23 da esperar, su `recall` de 0.394 y su `costo` de 1717 se calculan, pero no son definitivos. Como un fraude tarda hasta 21 días en ser detectado, juzgar hoy sería decidir con información incompleta.

**Respuesta 2: ¿Qué origen de tarjeta te salió para revisar? Ponlo en la unidad de quien paga: de cada 100 compras legítimas de ese grupo, ¿a cuántas el sistema las manda a revisión? ¿Y en el total?**

Salió tarjeta `extrangjera`, con 244 pagos y 0.098 falsas alarmas (24 compras en revisión). En total de cada 100 compras unas 4 van a revisión.

**Respuesta 3: Ese grupo aparece en las semanas en que el modelo funcionaba bien: el recall era 0.77 y 0.74. ¿Ajustar, retirar o seguir igual? ¿Quién tendría que decidirlo, y qué necesita saber?**

Ni retirar ni seguir, ajustar solo para ese grupo. Retirar no se justifica porque cumple con el obejtivo del recall, y seguir tampoco porque la carga de los errores aún es grande. Lo tiene que decidiar el cliente y el riesgo que lleva ajustar el modelo. Se necesita saber la cantidad de fraudes, cuanto cuesta un fraude no detectado y que pasa a un cliente legítimo cuando lo mandan a revisar.

**Si terminas antes: Cambia `HOY` a `"2026-12-21"` y corre de nuevo. ¿Qué cambia en la semana del 23, y por qué una semana de espera cambió la decisión?**

- Antes: `2026-11-23       66   0.394   1717   False     True    False   esperar`
- Después: `2026-11-23       82   0.402   2056    True     True     True   retirar`
Ahora hay más fraudes aunque el recall aumenta, también sube su costo por lo que se nos pide retirar al modelo.

## Ejercicio 3: el criterio de retirada de tu proyecto

Usa tu proyecto en [`psets/proyecto/`](../../psets/README.md). Esta vez no hay plantilla.

### Entregable: `docs/criterio_retirada.md`

- **Qué reemplaza al modelo** si se apaga: la línea base de tu PSet 3, una regla o el proceso de antes, y qué pierde quien usa las predicciones mientras tanto.
- **Las condiciones**, cada una con su respuesta (revisar, ajustar o retirar), una métrica que tu monitoreo ya registra (la de desempeño, la de deriva o una de sistema), el umbral, cuántos períodos seguidos tiene que cumplirse y por qué ese número.
- **Al menos una condición por grupo:** el grupo de tus datos donde un error del modelo cae sobre alguien distinto (una zona, un tipo de cliente, un producto), con su métrica desagregada y el mínimo de casos para juzgarlo. Si en tu proyecto ninguno aplica, explica por qué.
- **Qué riesgo justifica cada condición:** operativo (lo que cuesta un error) o ético (a quién perjudica y si puede reclamar).
- **Quién decide y quién se entera** en cada respuesta, y qué tiene que cumplir una versión nueva para volver a producción.
- **Lo que tu criterio no ve:** una situación en que el modelo empeora sin que ninguna condición se cumpla.

**¿Qué condición de tu criterio se hubiera cumplido ya, con los datos de tu monitoreo de las Semanas 13 y 14?**

Ninguna, en la semana servida el modelo gano naive los 7 días y en los 3 estados. La condición de `FOODS` en días `SNAP` no se pudo evaluar, la semana de prueba no tuvo ese tipo de días.

**¿En qué grupo de tus datos el error del modelo perjudica más, y por qué ese y no otro?**

En `FOODS` en los días `SNAP`, no es el error más grande sino donde cae sobre otra persona, ese día llegan cupones alimenticios y la demanda de comida sube. SI el modelo pide de mneos lo que falta es comida.

## Antes de la próxima sesión

**Sin lectura nueva.** La próxima sesión es el Laboratorio Integrador II: el recorrido de las Semanas 8 a 15 (warehouse en DuckDB, entrenamiento, registro, predicción por lotes, monitoreo y criterio de retirada) en un solo proyecto, sobre reservas de hotel. Llega con MLflow respondiendo en tu Codespace (`bash .devcontainer/mlflow-server.sh` desde la raíz si no responde). El PSet 4 vence ese día.
