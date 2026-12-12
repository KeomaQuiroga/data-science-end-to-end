# Semana 14, Sesión 2: Comunicación técnica y ejecutiva de los resultados

> Objetivo de la sesión: adaptar la presentación de los resultados y limitaciones de tu proyecto a una audiencia técnica y a una audiencia ejecutiva.

**Lectura previa de esta sesión:** ["How to Effectively Communicate Results to Stakeholders As a Data Scientist"](https://medium.com/@sahin.samia/how-to-effectively-communicate-results-to-stakeholders-as-a-data-scientist-711e88dd464f), Sahin Samia.

**Referencia de esta sesión:** *Designing Machine Learning Systems*, Cap. 11: The Human Side of Machine Learning.

## Requisitos antes de esta sesión

Nada nuevo que instalar. Hoy se escribe más de lo que se programa: los dos scripts preparan los números y los gráficos, y el trabajo es decidir qué se dice a quién.

## Antes de empezar

**A partir de la lectura previa:**

**Según el artículo, ¿qué hay que saber de la audiencia antes de preparar la presentación? ¿Qué recomienda hacer con la jerga técnica?**

Hay que identificvar el nivel técnico y los intereses o prioridades de la audiencia para adaptar el enfoque. Se recomienta evitar la jerga técnica o mantener los detalles técnicos claros y sencillos traduciendo a un lenguaje más comprensible para el público general.

**¿Qué lugar le da el artículo a las limitaciones y a la incertidumbre de los resultados?**

Incluir dentro de la transparencia para las preguntas y análisis de escenarios. Declaramos los supuestos limiatciones y grados de confianza; presentamos escenarios distintos y documentamos rigurosamente.

## Pregunta de apertura

**¿Qué cambia entre explicarle tu proyecto a otro científico de datos y a quien paga la factura? Escribe la primera oración que le dirías a cada uno.**

- **Otro científico:** Entrenamos un modelo X sobre este dataset con Y cantidad de registros para predecir Z.
- **Quien paga:** Identificamos que Z en los últimos meses ha ido bajando, por lo que construimos un modelo X que nos permite conocer las razones de porque Z baja y nos da medidas de advertencia antes que pase.

## Ejercicio 1: noviembre, para dos audiencias

**Carpeta:** [`starter/ejercicio1/`](./starter/ejercicio1/). [`tarifas_noviembre.csv`](./starter/ejercicio1/tarifas_noviembre.csv) tiene los 1156 viajes de noviembre del monitoreo de la Semana 13: la tarifa estimada por la versión 1, la cobrada y si el viaje tenía tarifa fija. [`graficos_tarifa.py`](./starter/ejercicio1/graficos_tarifa.py) calcula el resumen por semana y dibuja dos gráficos con los mismos datos, `grafico_tecnico.png` y `grafico_ejecutivo.png`. Los 3 `TODO`: el resumen, el gráfico técnico y el gráfico ejecutivo.

```
python graficos_tarifa.py
```

**Respuesta 1 (TODO 1): El MAE pasó de 1.18 a 4.29. Antes de calcularlo: ¿qué número de la tabla le dirías a la gerente de operaciones, que nunca oyó hablar del MAE?**

Diría los que pagan un 20% más de lo estimado, porque habla de pasajeros y sus viajes costando un 20% más de lo que dijimos y no de una métrica. Luego de la diferencia que está en dólares.

**Respuesta 2 (TODO 2 y 3): Los dos gráficos usan los mismos viajes. Haz una lista de todo lo que cambia entre uno y otro: la métrica, el título, la cantidad de series, los colores.**

| **Cambio** | **Grafico tecnico**                       | **Grafico ejecutivo**                       |
|------------|-------------------------------------------|---------------------------------------------|
| Titulo     | Descripcion del MAE semanal               | Descripcion del aumento desde cierta fecha  |
| Metrica    | MAE                                       | Porcentaje de viajes que pagaron un 20% mas |
| Series     | Taximetro y tarifa fija                   | Una sola sin leyenda                        |
| Colores    | Uno por serie para distinguir cada tarifa | Gris y rojo señalando el cambio             |

**Respuesta 3: Escribe las dos diapositivas. Cada una tiene un título que es una oración completa, el gráfico y como máximo cuatro líneas.**

**Diapositiva técnica (Para el equipo de datos):**

- **Titulo:** Desde el 16 de noviembre el MAE subió de 1.18 a 4.29 dólares.
- **Descripción:** Se midió el MAE de 1156 viajes uniendo rariga estimada con la cobrada. Se separa taxímetro y tarifa fija. Vemos que el modelo subestima, pues la tarifa cobrada supera a la estimada por apróximadamente 4$ en promedio. Los datos no dicen porqué cambio la tarifa.

**Diapositiva ejecutiva (Para la gerente de operaciones):**

- **Titulo:** Desde el 16 de noviembre los pasajeros pagan un 20% más de lo estimado.
- **Descripción:** Desde el 16 de noviembre el 47% de los viajes se cobró más de 20% de lo estimado, cuando antes erá de 3% a 6%. En promedio cada viaje cuesta 4$ más de lo estimado, se propone actualizar la estimación de los viajes cobrados.

## Durante el ConcepTest

**Tu voto, antes de discutir en pareja** (A, B, C o D):

_(tu voto)_

**Tu razonamiento:**

_(tu respuesta)_

**Después de discutir en pareja, ¿cambiaste de voto? ¿Por qué?**

_(tu respuesta)_

## Ejercicio 2: el fraude, en dólares

Solo o en pareja. Carpeta: [`starter/ejercicio2/`](./starter/ejercicio2/). El reporte técnico de la Semana 13 decía que el recall de la semana del 16 cayó de 0.74 a 0.28. [`costos_fraude.py`](./starter/ejercicio2/costos_fraude.py) lo traduce a dólares con los costos de la Semana 11 (40 por fraude no detectado, 3 por revisar un pago legítimo). Los pasos 1 a 3 tienen `TODO`: los errores por semana, su costo y el costo de una semana normal. Los pasos 4 (la oración para la gerencia) y 5 (lo que cuesta un mes así) solo tienen un comentario. Resuelve y corre `python comprobar.py` hasta que los cinco pasos digan `OK`; después, `python costos_fraude.py`.

**Respuesta 1: ¿Qué oración te dio el paso 4? ¿Qué le falta para que la gerente pueda decidir algo?**

Al gerente le falta la razón de porque fue la subida, que pasa si no se hace nada, propuestas para afrontar el problema y el costo de una suposición.
- **Oración:** `La semana del 2026-11-16, el fraude que no detectamos y las revisiones costaron 2359$, 2.7 veces una semana normal.

**Respuesta 2: Escribe el mensaje ejecutivo completo, en cinco oraciones como máximo: qué pasó, cuánto cuesta, qué recomiendan, qué necesitan y qué riesgo queda.**

La semana del 16 de noviembre del 2026, el sistema de fraude dejo pasar 55 de 76 fraudes contra la semana anterior que fue de 19 de 72 fraudes. El fraude no detectado csoto 2359$, 2.7 veces una semana normal. Se recomienda revisar el modelo y de ser necesario reentrenarlo con los fraudes confirmados de diciembre.

**Respuesta 3: El costo de 40 dólares por fraude no detectado es una suposición de la Semana 11. ¿Dónde lo dirías, en el mensaje ejecutivo o en el técnico? ¿Qué pasa con tu recomendación si el costo real fuera la mitad?**

Se diria en un mensaje técnico con `costo=no detectado * 40 + falsasa alarmas * 3`. Si el costo fuera de la mitad el costo se reduce a la mitad, pero la semana cuesta 2.5 veces a una semana normal, pues el problema está en fraudes no detectados (costo supuesto). Se mantiene la recomendación.

## Ejercicio 3: los resultados de tu proyecto, dos veces

Usa tu proyecto en [`psets/proyecto/`](../../psets/README.md). Esta vez no hay plantilla.

### Entregable 1: `docs/resultados_tecnico.pdf`

Una diapositiva para otra persona del equipo de datos: el modelo y la línea base, la métrica de la Semana 11 con su esquema de validación, lo que mostró el monitoreo y las limitaciones, con los números.

### Entregable 2: `docs/resultados_ejecutivo.pdf`

La misma diapositiva para quien decide si se usa el modelo: un título que dice la conclusión, el resultado en la unidad de quien decide (dinero, tiempo, casos), qué recomiendan, qué necesitan y qué no hace el modelo. Sin el nombre del algoritmo ni de la métrica.

Puedes armar las dos diapositivas en lo que prefieras (Google Slides, PowerPoint, Markdown exportado) y guardarlas en PDF.

**¿Qué número de tu proyecto usaste en la versión ejecutiva que no aparece en la técnica? ¿De dónde salió?**

Se usa 45 400$ menos de producto de más por semana. 450 600$ FRENTE A 495 900$ A PRECIO DE VENTA, y 5900$ menos de ventas no cubiertas. La tecnica da el mismo resultado como costo relativo. Los dólares sale de la semana de prueba.

**¿Qué limitación dejaste en las dos versiones, y cómo la dijiste en cada una?**

El modelo aprende de ventas y no de la demanda.
- **Tecnico:** La verdad son ventas no demanda. La deriva conceptual no se ve en el PSI.
- **Ejecutivo:** No ve la demanda que no se vendió, si se agota un producto cree que se vende menos y pide menos. No anticipamos a un competidor nuevo, notamos días después.

## Antes de la próxima sesión

**Lectura:** ["AI Model Lifecycle Management: From Development to Decommissioning"](https://blog.cognitiveview.com/ai-model-lifecycle-management-from-development-to-decommissioning/), CognitiveView.

Hoy escribiste "qué no hace el modelo" en una diapositiva. Ahora imagina que sí lo hace mal: ¿bajo qué condición apagarías el modelo de tu proyecto, y quién tendría que enterarse?

_(tu respuesta)_
