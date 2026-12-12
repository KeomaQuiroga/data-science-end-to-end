# Semana 14, Sesión 1: Monitoreo en producción II: deriva de datos y deriva conceptual

> Objetivo de la sesión: distinguir deriva de datos de deriva conceptual en el modelo de tu proyecto, y diseñar una alerta que detecte cuál de las dos lo está degradando.

**Lectura previa de esta sesión:** ["Data Drift vs. Concept Drift and Why Monitoring for Them is Important"](https://medium.com/whylabs/data-drift-vs-concept-drift-and-why-monitoring-for-them-is-important-a68c08b141f0), WhyLabs.

**Referencia de esta sesión:** *Designing Machine Learning Systems*, Cap. 9: Continual Learning and Test in Production.

## Requisitos antes de esta sesión

Nada nuevo que instalar. El Ejercicio 1 es un notebook (simula la deriva y elige el umbral); el Ejercicio 2, un script del servicio (la alerta queda ahí, corriendo con cada predicción).

## Antes de empezar

A partir de la lectura previa:

**Según el artículo, ¿qué es la deriva de datos y qué es la deriva conceptual? Da un ejemplo de cada una.**

- **Deriva de datos:** Cambios en los datos de entrada que alimentan al modelo. **Ej:** Un modelo entrenado con datos de ventas navideña se ocupa en otras épocas del año, cada época tiene distintos patrones de comptra, distintos descuentos y distintos productos populares.
- **Deriva conceptual:** Cambios en las relaciones entre las características de entrada y las variables objetivo que el modelo intenta predecir. **Ej:** Un modelo entrtenado para predecir el abandono de los clientes con datos históricos ve alreada la relación entre variables y el abandono tras realizar una campaña de marketing que cambia el comportamiento de los clientes.

**¿Por qué el artículo dice que hay que monitorear las dos, y no solo el desempeño del modelo?**

Permite detectar y corregir el problema a tiempo antes que sucedan errores. De igual forma, podemos prevenir riesgos en caso de querer introducir nuevos datos y mantener los objetivos y métricas que pida el negocio.

## Pregunta de apertura

Desde el 16 de noviembre, el modelo de la tarifa se equivoca casi cuatro veces más que en prueba. Los viajes que recibe son del mismo tipo que los de octubre: las mismas zonas, las mismas distancias, las mismas horas. ¿Qué cambió, entonces? ¿Lo hubieras detectado mirando solo los viajes que llegan?

_(tu respuesta)_

## Ejercicio 1: ¿deriva de datos o deriva conceptual?

**Carpeta:** [`starter/ejercicio1/`](./starter/ejercicio1/). [`ejercicio1_deriva.ipynb`](./starter/ejercicio1/ejercicio1_deriva.ipynb) entrena la versión 1 del modelo de la tarifa y simula semanas de 300 viajes: semanas normales, semanas de feriado con más viajes al aeropuerto (deriva de datos) y semanas con un aumento de la tarifa por taxímetro (deriva conceptual). Para cada una mide el PSI de dos features contra los viajes de entrenamiento y el MAE del modelo. Los 4 `TODO`: la fórmula del PSI, medir 200 semanas normales, y las dos derivas simuladas.

Corre todas las celdas antes de tocar nada (**Run All**).

**Respuesta 1 (TODO 1 y 2): Antes de medir las semanas normales, ¿qué PSI esperas para una semana en la que nada cambió? Después de medirlas: ¿cuál fue el máximo en 200 semanas?**

Un PSI bajo, tomar viajes al azar nunca reparte igual que los de entrenamiento. Pero se obtuvieron resultados distintos.
| **Metrica** | **PSI distancia** | **PSI zona** | **MAE** |
|-------------|-------------------|--------------|---------|
| mean        | 0                 | 0            | 1.2691  |
| 95%         | 0                 | 0            | 1.2691  |
| max         | 0                 | 0            | 1.2691  |

Luego de completarlos tenemos un PSI de 0.0174 y MAE 1.1695. Los 200 viajes:

| **Metrica** | **PSI distancia** | **PSI zona** | **MAE** |
|-------------|-------------------|--------------|---------|
| mean        | 0.0497            | 0.0354       | 1.1639  |
| 95%         | 0.0923            | 0.0795       | 1.2672  |
| max         | 0.1214            | 0.1091       | 1.3164  |


**Respuesta 2 (TODO 3 y 4): Antes de correr, ¿qué esperas que pase con el PSI y con el MAE en la semana de feriado? ¿Y en la semana del aumento?**

El PSI sube y el MAE se mantiene, esto porque los viajes al aeropuerto ya entraban en entrenamiento. En la semana del aumento el PSI no deberia cambiar mucho por ser los mismo viajes, pero el MAE si debería subir al estimar tarifas viejas.

**Respuesta 3 (Paso 4): En la semana de feriado con peso 8, el PSI es más de diez veces el de una semana normal. ¿Empeoró el modelo? ¿Por qué?**

El modelo no empeoro, pues su MAE es 0.944, menos que una semana normal. Cambia los viajes que llegan, pero no la relación entre viaje y su tarifa. Además hay viajes con tarifa fija, el modelo predice casi sin error.

**Respuesta 4 (Paso 5): ¿Qué umbral de PSI elegirías para la alerta, y con qué dos números de la tabla lo justificas?**

El umbral de 0.15, tengo 0 falsas alarmaes y una detección de 97.5% en feriado.

**Lo que mostró la simulación:**

| **Escenario** | **PSI de distancia** | **PSI de zona** | **MAE** |
|---|---|---|---|
| Semanas normales (máximo de 200) | 0.0497 | 0.0354 | 1.1639 |
| Feriado, aeropuerto ×4 | 0.2211 | 0.1965 | 1.0441 |
| Aumento de 20% | 0.0767 | 0.0615 | 4.1638 |

## Durante el ConcepTest

**Tu voto, antes de discutir en pareja** (A, B, C o D):

_(tu voto)_

**Tu razonamiento:**

_(tu respuesta)_

**Después de discutir en pareja, ¿cambiaste de voto? ¿Por qué?**

_(tu respuesta)_

## Ejercicio 2: la alerta, en el servicio

**Solo o en pareja. Carpeta:** [`starter/ejercicio2/`](./starter/ejercicio2/). El servicio de la tarifa de la sesión pasada tiene ahora una ruta `/deriva`. [`deriva.py`](./starter/ejercicio2/deriva.py) trae `MonitorDeDeriva`: guarda los últimos 300 viajes que recibió el servicio y calcula el PSI de `distancia_km` y de `zona_origen` contra la referencia que guarda `entrenar.py` (`referencia_deriva.json`), con el umbral de 0.15. Los pasos 1 a 3 tienen `TODO` (las proporciones numéricas, las categóricas y el PSI); los pasos 4 (guardar solo los últimos viajes) y 5 (el estado, con la alerta) solo tienen un comentario. Resuelve y corre `python comprobar.py` hasta que los cinco pasos digan `OK`. **Después:**

```
python entrenar.py
python simular_semanas.py
```

[`simular_semanas.py`](./starter/ejercicio2/simular_semanas.py) manda al servicio una semana normal, una de feriado y una del aumento, y muestra `/deriva` después de cada una (no lo modifiques).

**Respuesta 1: ¿Qué dijo `/deriva` después de cada semana? ¿Alguna alerta te sorprendió, o te faltó?**

Solto
```
Despues de la semana normal: {'viajes_en_ventana': 300, 'psi': {'distancia_km': 0.0534, 'zona_origen': 0.0546}, 'alerta': False}
Despues de la semana feriado: {'viajes_en_ventana': 300, 'psi': {'distancia_km': 0.258, 'zona_origen': 0.2211}, 'alerta': True}
Despues de la semana aumento: {'viajes_en_ventana': 300, 'psi': {'distancia_km': 0.0578, 'zona_origen': 0.0477}, 'alerta': False}
```
Sorprende que la alerta se encienda en una semana normal y no cuando el modelo falla que es la semana de aumento.

**Respuesta 2: La alerta del monitor no dijo nada en la semana del aumento, que es la que más empeora el modelo. ¿Qué alerta de la sesión pasada sí la habría visto, y por qué tarda más?**

La alerta del aumento si la habría visto, porque compara lo estimado con lo cobrado y lo último es justo lo que cambia. En este caso no se guardan tarifas cobradas, por lo que nop podemos ver el MAE con exactitud. Tarda más porque necesita la verdad, la tarifa cobrada llega cuando el viaje termina y el sistema lo anota.

**Respuesta 3: Escribe la regla que usaría el equipo para decidir, con las dos alertas (la de deriva de este ejercicio y la del MAE de la sesión pasada), si lo que pasa es deriva de datos, deriva conceptual o nada. ¿Qué haría en cada caso?**

Supongamos el umbral del PSI del ejercicio anterior y su MAE.
- **PSI bajo y MAE normal:** Seguir con el modelo, sin cambios.
- **PSI bajo y MAE alto:** Sucede la deriva conceptual hay que buscar que cambio y reentrenar con viajes posteriores al cambio. 
- **PSI alto y MAE normal:** Deriva de datos, registar el cambio (donde y cuando ocurrio).
- **PSI alto y MAE alto:** Revisar si es un error de deriva de datos, corregir la fuente y reentrenar con nuevos datos.

**Si terminas antes: El monitor mira solo dos features. Inventa una semana con deriva de datos que este monitor no vería. ¿Empeoraría el modelo?**

Se creo `semana_nueva.py` que arma semanas de 300 viajes y se pasa por `MonitorDeDeriva`. 

```
Faltantes de distancia en entrenamiento: 0.008
0% sin distancia: PSI distancia 0.052, PSI zona 0.035, alertas 0/20, MAE 1.18
50% sin distancia: PSI distancia 0.087, PSI zona 0.035, alertas 0/20, MAE 4.69
90% sin distancia: PSI distancia 0.652, PSI zona 0.035, alertas 19/20, MAE 7.58
todos pagan en efectivo: PSI distancia 0.100, PSI zona 0.040, alerta False, MAE 1.20
todos en hora pico: PSI distancia 0.135, PSI zona 0.012, alerta False, MAE 1.18
```

La app deja de mandar `distancia_km` en la mitad de los viajes (en entrenamiento falta solo en el 0.8%). El PSI de distancia queda en 0.087 y el de zona en 0.035, ambos por debajo de 0.15, y no hubo ninguna alerta en 20 semanas. El MAE pasa de 1.18 a 4.69, unas 4 veces. 

**No toda deriva invisible daña al modelo.** Una semana en la que todos pagan en efectivo (PSI 0.100 / 0.040, MAE 1.20) o en la que todos viajan en hora pico (PSI 0.135 / 0.012, MAE 1.18) tampoco enciende la alerta, y el modelo no empeora: son features que pesan poco, y sus valores ya estaban en el entrenamiento.

**Cómo se arregla:** vigilar también la proporción de valores faltantes de cada campo (por ejemplo, alertar si `distancia_km` falta en más del 5% de la ventana), y no solo la distribución de los valores que llegan.

## Ejercicio 3: la deriva de tu proyecto

Usa tu proyecto en [`psets/proyecto/`](../../psets/README.md) y el servicio instrumentado de la sesión pasada. Esta vez no hay plantilla.

### Entregable 1: la simulación, en `monitoreo/`

Un notebook o un script que, con tus datos de prueba:

- mida el PSI de al menos dos de tus features en ventanas normales (del tamaño de lo que recibe tu servicio en un período), para saber cuánto se mueve sin que nada cambie;
- simule una deriva de datos y una deriva conceptual que tengan sentido en tu problema, y mida el PSI y tu métrica de la Semana 11 en cada una;
- elija el umbral de la alerta con esos números, y guarde la referencia que necesita el servicio.

### Entregable 2: la alerta, en el servicio

Un monitor de deriva en tu servicio (puedes adaptar `deriva.py`) con una ruta que diga el PSI de la ventana actual y si hay alerta, y una prueba en `servicio/test_api.py` que compruebe que la alerta se enciende con una ventana alejada de la referencia.

### Entregable 3: `docs/monitoreo.md`

Agrega la sección **Deriva**: la tabla de la simulación, el umbral elegido y por qué, y qué deriva no detecta tu alerta.

**En tu proyecto, ¿qué deriva de datos es la más probable, y empeoraría tu modelo? ¿Y qué deriva conceptual?**

Precios y nivel de ventas por temporada. Precios puede empeorar al modelo porque es una característica esencial. La temporada casi no cambia el WAPE, pero si sube el costo quedandose corto en algunos casos. Dentro de la deriva conceptual puede existir un cambio de demanda, un competidor abre o un cambio en el programa SNAP.

**Si tu alerta de deriva se enciende y tu métrica de desempeño no cambia, ¿qué haces?**

Revisar antes de reentrenar, primero se busca la causa. Si es un error de datos se corrige, si necesita un cambio se anota y se mira el cambio en el WAPE. Si se queda la deriva se actualiza con semanaas recientes para que la alerta vuelva a servir, si sube el WAPE se reentrena.

## Antes de la próxima sesión

**Lectura:** ["How to Effectively Communicate Results to Stakeholders As a Data Scientist"](https://medium.com/@sahin.samia/how-to-effectively-communicate-results-to-stakeholders-as-a-data-scientist-711e88dd464f), Sahin Samia.

En las últimas cuatro sesiones construiste un servicio, un registro, métricas y alertas, con PSI, MAE, p95 y recall. ¿Qué cambia entre explicarle tu proyecto a otro científico de datos y a quien paga la factura? Escribe la primera oración que le dirías a cada uno.

_(tu respuesta)_
