# Semana 15, Sesión 2: Laboratorio Integrador II

> Objetivo: aplicar de forma integrada los temas de modelado, despliegue, monitoreo y comunicación del curso.

**Sin lectura nueva.**

## El caso

Dos hoteles en Portugal, uno de ciudad y uno de playa. Cada lunes, el área de ingresos decide qué habitaciones de las llegadas de esa semana vuelve a vender, apostando a que esas reservas se van a cancelar. Las dos formas de equivocarse no cuestan lo mismo:

| Error | Qué pasa | Costo |
|---|---|---|
| Se sobrevende y el huésped llega | Hay que alojarlo en otro hotel | 200 euros |
| No se sobrevende y la reserva se cancela | La habitación queda vacía | 100 euros |

Tu trabajo: un modelo que estime la probabilidad de cancelación de cada reserva, puesto a correr cada lunes, vigilado mes a mes y explicado al stakeholder del negocio.

## Los datos

[`starter/reservas_hotel.parquet`](./starter/reservas_hotel.parquet): 119 208 reservas con llegada entre el 1 de julio de 2015 y el 31 de agosto de 2017, de [Hotel booking demand](https://www.kaggle.com/datasets/jessemostipak/hotel-booking-demand) (Kaggle). Las publicaron Nuno Antonio, Ana de Almeida y Luís Nunes en [*Data in Brief*, 22 (2019), 41-49](https://doi.org/10.1016/j.dib.2018.11.126), con licencia CC BY 4.0. La descripción de cada columna está en la página de Kaggle; el objetivo es `is_canceled`.

El archivo ya está limpio: la fecha de llegada viene armada en `arrival_date`, el texto `"NULL"` de `country`, `agent` y `company` es un nulo, y se quitaron 180 reservas sin huéspedes y 2 con una tarifa imposible. Las filas idénticas se conservan: el dataset no trae identificador (`id_reserva` es el número de fila del original), y los autores dicen que cada fila es una reserva.

## Cómo se trabaja

Todo corre desde la carpeta `starter/`, con MLflow en el puerto 5050:

```
cd laboratorios/semana-15-sesion-02/starter
```

Son seis etapas. En cada una completas los `TODO` del archivo que dice la tabla, corres el script y después `python comprobar.py`. Pasas a la siguiente etapa cuando la tuya dice `OK`: cada script lee lo que dejó el anterior. Los scripts corren sin resolver; la salida de la primera corrida es parte del laboratorio.

| Etapa | Integra | Archivos | `TODO` |
|---|---|---|---|
| 1. El warehouse | Semanas 5 y 11 | `cargar.py` | 1 y 2 |
| 2. Entrenar y elegir | Semanas 9 a 11 | `entrenar.py`, `hotel.py` | 3 a 5 |
| 3. Registrar | Semanas 11 y 13 | `registrar.py` | 6 y 7 |
| 4. Puntuar la semana | Semana 12 | `puntuar_semana.py`, `test_puntuar_semana.py` | 8 a 10 |
| 5. Monitorear y decidir | Semanas 13 a 15 | `monitorear.py` | 11, y dos pasos sin `TODO` |
| 6. Comunicar | Semana 14 | este README | |

`hotel.py` es lo que comparten todas las etapas: las columnas del modelo, la preparación, los costos y `leer(periodo)`, que trae un período desde DuckDB.

## Etapa 1: el warehouse

`cargar.py` crea `hotel.duckdb` con la tabla `reservas` y la vista `reservas_modelo`, que agrega el período de cada reserva: entrenamiento hasta 2016, validación de enero a abril de 2017 y producción de mayo a agosto de 2017. El período de producción hace de "el futuro": el modelo no lo ve hasta la Etapa 5.

```
python cargar.py
```

- [X] Corrí `cargar.py` sin resolver y leí el período provisional.
- [X] TODO 1: el período sale de `arrival_date`.
- [X] TODO 2: el resumen por período muestra reservas, tasa de cancelación y fechas.
- [X] `comprobar.py` dice `Etapa 1: OK`.

**Respuesta 1 (TODO 1 y 2): Con el período provisional, ¿desde qué fecha empezaba la validación? Si el modelo se usa por primera vez en enero de 2017, ¿qué sabría al entrenar que ese día todavía no existe?**

La validación empezaba el 2015-07-01, un 20% al azar hasta 2017-04-30, el entrenamiento llega hasta 2017-04-30. Si se usa por primera vez, sabría como terminaron las reservas de enero a abril del 2017, el período de validación mide que tan bien el modelo recuerda el período, no que tan bien predice el futuro.

## Etapa 2: entrenar y elegir

`entrenar.py` entrena una regresión logística (la línea base) y un bosque aleatorio, elige el umbral de cada uno por costo en validación y deja las dos corridas en el experimento `cancelaciones-hotel` de MLflow.

```
python entrenar.py
```

- [X] TODO 3: `mejor_umbral` devuelve el umbral de menor costo.
- [X] TODO 4: cada corrida guarda sus métricas y el pipeline como artefacto `modelo`.
- [X] Corrí `entrenar.py` y leí el costo de los dos modelos.
- [X] TODO 5 (`hotel.py`): quité la columna que no se conoce al puntuar, y volví a correr `entrenar.py`.
- [ ] `comprobar.py` dice `Etapa 2: OK`.

**Respuesta 2 (antes del TODO 5): Costo 0 y recall 1.0 en los dos modelos. ¿Qué columna lo explica? ¿Qué día se conoce su valor?**

Es `reservation_status`, de aquí se sabe si una reserva aún está activa o ya fue cancelada, es la columna objetivo `is_canceled`. Por eso el baseline llega con um umbral más bajo que el random forest.

**Respuesta 3 (después del TODO 5): ¿Qué modelo gana, con qué umbral y qué costo? ¿Cuánto ahorra, en euros y en porcentaje, frente a no sobrevender nunca?**

Ahora gana el random forest, tiene un mejor umbral (0.5) y costo menor (421 900) que el baseline (umbral de 0.55 y costo de 444 100). El ahorro es de 251 700 euros (37.36%). 

## Etapa 3: registrar

`registrar.py` toma la corrida más barata de la última ejecución de `entrenar.py`, la registra como una versión nueva de `cancelaciones-hotel` con su umbral como etiqueta y le pone el alias `produccion`.

```
python registrar.py
```

- [X] TODO 6: las corridas quedan ordenadas por `metrics.costo_validacion`.
- [X] TODO 7: la versión nueva tiene el alias `produccion`.
- [X] Vi la versión, su etiqueta `umbral` y su corrida en la pestaña **Models** de MLflow.
- [X] `comprobar.py` dice `Etapa 3: OK`.

**Respuesta 4: En MLflow, el experimento tiene también las corridas con costo 0. ¿Por qué `registrar.py` no eligió una de ellas? Si alguien pregunta dentro de un mes con qué columnas se entrenó el modelo de `produccion`, ¿dónde lo ves**

Porque `registrar.py` filtra antes de ordernar, corridas de costo 0 pertenecen a la ejecucion previa de `entrenar.py` (antes del TODO), por lo que no entra. Se entra a MLflow, se selecciona el modelo (`cancelaciones-hotel`) y se selecciona el modelo deseado. En la pestaña de `Overview` en el cuadro de `parameters` aparecen las columnas con las que el modelo fue entrenado.

## Etapa 4: puntuar la semana

`puntuar_semana.py` carga la versión `produccion` y su umbral desde el registro, trae de DuckDB las llegadas de la semana y escribe `semana_<lunes>.csv`, con la versión que puntuó cada reserva.

```
python puntuar_semana.py 2017-08-07
pytest -v
```

- [X] TODO 8: la consulta trae las llegadas del lunes al domingo.
- [X] TODO 9: `puntuar` devuelve las cinco columnas del docstring.
- [X] TODO 10: `test_sobrevender_sigue_al_umbral` tiene sus `assert`, y `pytest -v` pasa.
- [X] `comprobar.py` dice `Etapa 4: OK`.

**Respuesta 5: ¿Cuántas llegadas tiene la semana del 7 de agosto y cuántas se sobrevenden? Esta decisión se toma en lote, el lunes. ¿Qué tendría que pasar en el hotel para que hiciera falta puntuar cada reserva en línea, al momento de hacerla?**

Tiene 1089 llegadas y 236 para sobrevender, umbral de 0.5. Puntuar en línea haría falta si la decisión tuviera que tomarse el momento de reservar, por ejemplo si el hotel decide si al reservar se pide deposito, la tarifa que se ofrece o si se acepta reservas cuando está lleno.

**Respuesta 6 (TODO 10): Antes de escribir los `assert`, ¿qué decía `pytest` de `test_sobrevender_sigue_al_umbral`? ¿Por qué eso no prueba nada?**

Todos los test pasaban, no prueba nada pues una prueba sin `assert` solo verifica que no se lance una excepción y no falla por un resultado equivocado.

## Etapa 5: monitorear y decidir

`monitorear.py` puntúa las reservas de mayo a agosto de 2017 con la versión `produccion` y arma, mes por mes, el recall, el costo con y sin modelo, el PSI de `lead_time` contra el entrenamiento y una decisión. Después, la tasa de reubicación de los huéspedes de Portugal y del resto. El criterio está en las constantes del principio del archivo.

```
python monitorear.py
```

- [X] TODO 11: `psi`, la misma función de la Semana 14, Sesión 1.
- [X] `con_decision`, sin `TODO`: sigue el docstring.
- [X] `reubicados_por_grupo`, sin `TODO`: sigue el docstring.
- [X] `comprobar.py` dice `Etapa 5: OK`.

**Respuesta 7: ¿Qué meses dicen `ajustar`, y por cuál de las dos condiciones cada uno? ¿Algún mes dice `retirar`? ¿Qué significa eso en euros?**

Julio y Agosto tienen `ajustar`. En Julio por el PASI de `lead_time` y su recall, en Agosto solo por su recall. Ningún mes dice `retirar`. En euros nos dice que ahorra 30 600 en JUlio y 34 200 en Agosto.

**Respuesta 8: El PSI compara cada mes contra todo el entrenamiento, que incluye eneros y febreros. ¿El PSI de julio mide deriva, o mide el verano? ¿Contra qué referencia compararías julio de 2017?**

Mide sobre todo el verano, compara contra todo el entrenamiento.

**Respuesta 9: ¿Qué meses salen para revisar? De cada 100 huéspedes de Portugal que llegaron en julio, ¿a cuántos se reubicó? ¿Y del resto? `country` es una columna del modelo: ¿la dejarías? ¿Qué necesitas saber para decidirlo, y quién decide?**

Solo Julio y Agosto salen para `revisar`. En Julio fue 13 de cada 100 de Portugal y 9 de cada 100 del resto. No decidiría solo con el costo si dejar o no `country`; se necesita cuanto cuesta quitarla y si es ético tratar distinto a los clientes por su país de origen.

## Etapa 6: comunicar

Con los números de `monitoreo.csv` y `reubicados.csv`, escribe lo que le dirías el 1 de septiembre de 2017 a la gerencia del hotel, que decide si el modelo sigue.

**El título (la conclusión, en una oración):**

El modelo ahorra dinero todos los meses y debe seguir. Necesita reentrenamiento pues el ahorro bajo un 42% en Mayo y entre 15% a 19% en Julio y Agosto.

**El número que la sostiene, en euros, con su supuesto:**

274 100 euros ahorrados de Mayo a Agosto de 1017. Con el modelo los errores costaron 625 700 euros y sin modelo habría costado 899 800 euros. Por mes el ahorro fue:
- **Mayo:** 625 700
- **Junio:** 92 400
- **Julio:** 30 600
- **Agosto:** 34 200
El supuesto fue reubicar a un huesped cuesta 200 euros, una habitación vacía 100 euros.

**La limitación que tienen que conocer:**

El modelo detecta menos cancelaciones, la validación encontraba 58 de 100, Julio 47 de 100 y Agosto 44 de 100. Adicionalmente, los huespedes que si llegaron se reubican más a los de Portugal frente al resto. 

**El pedido (qué decisión necesitas de ellos):**

1. Aprobar que el modelo continue en el resto del año.
2. Reentrenarlo con nuevas reservas, pues para Julio y Agosto piden ajuste.
3. Decidir si se debe utilizar el país de origen del cliente.

## Checklist final

- [X] `python comprobar.py` dice `OK` en las cinco etapas.
- [X] `pytest -v` pasa.
- [X] Las nueve respuestas y la Etapa 6 están escritas, con sus números.
- [X] Hiciste commit y push de `starter/` y de este README a tu fork (`hotel.duckdb` y el registro de MLflow no se suben).

**Si terminas antes: Agrega `assigned_room_type` a `CATEGORICAS`, vuelve a correr `entrenar.py` y compara el costo. ¿Cuándo se conoce el tipo de habitación asignada? ¿La usarías para puntuar la semana?**

- **Baseline:** Umbral 0.55 y costo de 441 200 euros
- **Bosque:** Umbral de 0.45 y costo de 419 200 euros.

El modelo elegido baja su costo en validación y el baseline también (pero en menor medida). Pero con el tipo de habitación asignada se conoce si el huesped llega y se registra en el hotel. No se usa para puntual la semana, es una fuga como lo fue `reservation_status`.