import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from modelado.pipeline_proyecto import COLUMNAS, OBJETIVO, cargar_datos, dividir, metricas
from servicio.deriva import proporciones_numericas, psi

PROYECTO = Path(__file__).resolve().parent.parent
VIGILADAS = ["SELL_PRICE", "unidades_hace_7d"]
VENTANA = 30_000

datos = cargar_datos()
X_ent, X_prueba, y_ent, y_prueba, division = dividir(datos)
modelo = joblib.load(PROYECTO / "servicio" / "modelo.joblib")

# 1. Referencia
referencia = {}
for c in VIGILADAS:
    cortes = sorted(set(np.round(X_ent[c].dropna().quantile(np.linspace(0.1, 0.9, 9)).tolist(), 4)))
    referencia[c] = {"cortes": cortes, "proporciones": proporciones_numericas(X_ent[c].tolist(), cortes).tolist()}


def medir(escenario, tipo, X, y):
    filas = []
    fechas = datos.loc[X.index, "DATE"]
    for fecha, idx in X.groupby(fechas).groups.items():
        Xd = X.loc[idx]
        fila = {"escenario": escenario, "tipo": tipo, "fecha": str(fecha.date()), "filas": len(Xd)}
        for c in VIGILADAS:
            fila[f"psi_{c}"] = psi(referencia[c]["proporciones"], proporciones_numericas(Xd[c].tolist(), referencia[c]["cortes"]))
        if y is not None:
            fila.update(metricas(y.loc[idx], modelo.predict(Xd[COLUMNAS]), Xd["SELL_PRICE"]))
        filas.append(fila)
    return filas


filas = medir("normal (entrenamiento)", "sin cambio", X_ent, None)
filas += medir("normal (prueba)", "sin cambio", X_prueba, y_prueba)
filas += medir("precios +15 %", "datos", X_prueba.assign(SELL_PRICE=X_prueba["SELL_PRICE"] * 1.15), y_prueba)
filas += medir("ventas +30 %", "datos", X_prueba.assign(unidades_hace_7d=X_prueba["unidades_hace_7d"] * 1.3),
               y_prueba * 1.3)
filas += medir("competidor: demanda -25 %", "conceptual", X_prueba, y_prueba * 0.75)
sim = pd.DataFrame(filas)
sim.round(4).to_csv(PROYECTO / "monitoreo" / "deriva_simulacion.csv", index=False)

columnas = [f"psi_{c}" for c in VIGILADAS] + ["wape", "costo_relativo"]
print(sim.groupby(["escenario", "tipo"], sort=False)[columnas].agg(["mean", "max"]).round(4).to_string())


# 2. Umbral
normal = sim.loc[sim["tipo"] == "sin cambio", [f"psi_{c}" for c in VIGILADAS]].to_numpy().max()
umbral = round(max(0.1, 2 * normal), 3)
print(f"\nPSI maximo sin cambios: {normal:.4f} -> umbral {umbral}")
for nombre, d in sim.groupby("escenario", sort=False):
    alerta = (d[[f"psi_{c}" for c in VIGILADAS]].max(axis=1) > umbral).sum()
    print(f"  {nombre:<28} alerta en {alerta} de {len(d)} dias")

(PROYECTO / "servicio" / "referencia_deriva.json").write_text(
    json.dumps({"ventana": VENTANA, "umbral": umbral, "features": referencia}, indent=2))
print("Referencia guardada en servicio/referencia_deriva.json")