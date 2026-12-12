import json
from pathlib import Path

import pandas as pd

from modelado.pipeline_proyecto import cargar_datos, metricas

PROYECTO = Path(__file__).resolve().parent.parent

registro = [json.loads(l) for l in open(PROYECTO / "monitoreo" / "predicciones.jsonl")]
pred = pd.DataFrame(registro).explode(["fechas", "unidades_por_dia", "unidades_hace_7d", "sell_price"])
pred = pred.rename(columns={"fechas": "DATE", "item_id": "ITEM_ID", "store_id": "STORE_ID"})
pred["DATE"] = pd.to_datetime(pred["DATE"])

verdad = cargar_datos()[["ITEM_ID", "STORE_ID", "DATE", "UNITS"]]
unido = pred.merge(verdad, on=["ITEM_ID", "STORE_ID", "DATE"], how="left")

filas = []
for (fecha, version), g in unido.groupby(["DATE", "version_modelo"]):
    con = g[g["UNITS"].notna()]
    fila = {"fecha": str(fecha.date()), "version": version, "predicciones": len(g), "con_verdad": len(con),
            "desvio_vs_naive": g["unidades_por_dia"].astype(float).sum() / g["unidades_hace_7d"].astype(float).sum() - 1}
    fila.update(metricas(con["UNITS"], con["unidades_por_dia"].astype(float), con["sell_price"].astype(float)))
    fila["wape_naive"] = metricas(con["UNITS"], con["unidades_hace_7d"].astype(float).fillna(0), con["sell_price"].astype(float))["wape"]
    filas.append(fila)

tabla = pd.DataFrame(filas).sort_values(["fecha", "version"])
semana = unido[unido["UNITS"].notna()].groupby("version_modelo").apply(
    lambda g: pd.Series(metricas(g["UNITS"], g["unidades_por_dia"].astype(float), g["sell_price"].astype(float))))
tabla.round(4).to_csv(PROYECTO / "monitoreo" / "desempeno.csv", index=False)

print(tabla.round(4).to_string(index=False))
print("\nSemana completa por version:")
print(semana.round(4).to_string())