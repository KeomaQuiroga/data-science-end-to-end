# Criterio de retirada del modelo

## Qué lo reemplaza

**Naive estacional**: Cada día se pronostica lo que vendió la misma serie 7 días antes. Es el baseline del proyecto, no necesita entrenamiento ni servicio.

## Condiciones

- **Revisar:** Alguien mira qué pasó; el modelo sigue
- **Ajustar:** Reentrenar con las semanas recientes y pasar la versión nueva por el criterio de promoción de `despliegue.md`
- **Retirar:** El pedido sale con el naive hasta que una versión nueva cumpla el criterio de vuelta.

| # | Métrica y umbral | Períodos seguidos | Respuesta | Riesgo |
|---|---|---|---|---|
| 1 | El lote no termina antes del pedido o hay errores de servidor en `/metricas` | 1 | **Revisar**; esa semana, el naive para las series sin pronóstico | Operativo: sin pronóstico no hay pedido |
| 2 | Lo mismo | 3 | **Retirar** hasta corregir el servicio | Operativo |
| 3 | Desvío frente al naive fuera de ±20 % en algún día | 1 | **Revisar antes de mandar el pedido** | Operativo: es lo único que se sabe antes de pedir; en la prueba osciló entre −6,3 % y −1,2 % |
| 4 | PSI de `SELL_PRICE` o `unidades_hace_7d` > 0,02 en el lote | 2 | **Revisar** la causa (inflación, temporada, carga incompleta) | Operativo: la entrada dejó de parecerse a la del entrenamiento |
| 5 | WAPE semanal del modelo ≥ WAPE del naive | 2 | **Ajustar** (reentrenar) | Operativo: el modelo dejó de pagar su costo. En la prueba ganó los 7 días por 0,04 a 0,09; una semana perdida puede ser ruido, dos no |
| 6 | Lo mismo | 4 | **Retirar** | Operativo: un mes perdiendo contra el naive después de reentrenar |
| 7 | Sesgo semanal por debajo de −10 % | 2 | **Ajustar** | Operativo: faltan productos, el error más caro (5 veces el sobrante) |
| 8 | **Por grupo: FOODS en días SNAP.** Sesgo de esas filas por debajo de −10 %, con al menos 10.000 filas en la semana | 2 | **Ajustar**; 2 semanas más: esas series vuelven al naive | **Ético:** ver abajo |
| 9 | **Por grupo: estado.** WAPE del modelo ≥ WAPE del naive en CA, TX o WI | 2 | **Ajustar**; 4 semanas: ese estado vuelve al naive | Operativo: Wisconsin ya es el peor (WAPE 0,852 frente a 0,834 de CA y 0,833 de TX) y el que más sobreestima (sesgo +11,1 %) |

**Error cae sobre otra persona:** Los días SNAP llegan los cupones alimenticios a hogares de bajos ingresos, que solo sirven para comida. En entrenamiento, una fila de `FOODS` en día SNAP vende en promedio 2,26 unidades, frente a 1,30 del resto de las filas. Si el modelo subestima ahí faltará comida, por eso se mide aparte aunque el sesgo total esté bien. 

## Quién decide y quién se entera

| Respuesta | Decide | Se entera |
|---|---|---|
| Revisar | Quien mantiene el modelo | El planificador de inventario, antes de mandar el pedido |
| Ajustar | Quien mantiene el modelo entrena y propone; el responsable de planificación aprueba la promoción | Planificación y los gerentes de las tiendas del grupo afectado |
| Retirar | El responsable de planificación (las condiciones 2 y 6 se aplican sin discusión) | Planificación, gerencia de las tiendas y el equipo de datos; queda como tag `retirada_de_produccion` en el registro |

**Para volver:** una versión nueva tiene que cumplir el criterio de promoción de `despliegue.md` con las semanas más recientes, ganarle al naive en los tres estados, tener el sesgo de FOODS en días SNAP por encima de −10 % y pasar 2 semanas en modo sombra (como la versión 2 en `monitoreo.md`) sin cumplir ninguna condición.

## Lo que el criterio no ve

**Demanda del modelo:** La verdad son las ventas no la demanda. Si el modelo subestima una serie, se pide menos. la semana siguiente esas ventas bajas entran como `unidades_hace_7d` y el modelo pronostica todavía menos. Ya pasa en las series con ventas en cero hace 7 días (53 % de las filas de prueba), donde el modelo se queda corto (sesgo −7,7 %). 