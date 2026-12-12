import argparse

import joblib
import numpy as np
import pandas as pd
from fastapi.testclient import TestClient

from modelado.pipeline_proyecto import COLUMNAS, cargar_datos, dividir

parser = argparse.ArgumentParser()
parser.add_argument("--modelo")
parser.add_argument("--version")
parser.add_argument("--tanda", type=int, default=2000)
args = parser.parse_args()

from servicio import api

if args.modelo:
    api.modelo, api.version_modelo = joblib.load(args.modelo), args.version

datos = cargar_datos()
X_ent, X_prueba, *_ = dividir(datos)
prueba = datos.loc[X_prueba.index]
inicio = prueba["DATE"].min()
historia = datos[(datos["DATE"] >= inicio - pd.Timedelta(days=7)) & (datos["DATE"] < inicio)]
ventas = historia.pivot_table(index=["ITEM_ID", "STORE_ID"], columns="DATE", values="UNITS")
ventas = ventas.reindex(columns=pd.date_range(inicio - pd.Timedelta(days=7), periods=7))

series = []
for (item, tienda), g in prueba.groupby(["ITEM_ID", "STORE_ID"]):
    g = g.set_index("DATE").reindex(pd.date_range(inicio, periods=7))
    if (item, tienda) in ventas.index:
        previas = [None if pd.isna(v) else float(v) for v in ventas.loc[(item, tienda)]]
    else:
        previas = [None] * 7
    dias = [{"sell_price": None if pd.isna(f.SELL_PRICE) else float(f.SELL_PRICE),
             "event_type_1": None if pd.isna(f.EVENT_TYPE_1) else f.EVENT_TYPE_1,
             "is_snap": bool(f.IS_SNAP == 1)} for f in g.itertuples()]
    series.append({"item_id": item, "store_id": tienda, "ventas_previas": previas, "dias": dias})

cliente = TestClient(api.app)
for k in range(0, len(series), args.tanda):
    r = cliente.post("/predecir", json={"fecha_inicio": str(inicio.date()), "series": series[k:k + args.tanda]})
    assert r.status_code == 200, r.text

# features del servicio
muestra = api.Peticion(fecha_inicio=inicio.date(), series=series[:args.tanda])
servicio = api.calcular_features(muestra).set_index(["ITEM_ID", "STORE_ID", "DATE"])

tabla = prueba.set_index(["ITEM_ID", "STORE_ID", "DATE"])
comunes = servicio.index.intersection(tabla.index)
num = ["SELL_PRICE", "unidades_hace_7d", "IS_SNAP", "IS_WEEKEND", "IS_EVENT_DAY", "es_snap_comida"]
dif = np.nanmax(np.abs(servicio.loc[comunes, num].to_numpy(float) - tabla.loc[comunes, num].to_numpy(float)))
cat_iguales = (servicio.loc[comunes, ["DEPT_ID", "WEEKDAY"]].astype(str).values
               == tabla.loc[comunes, ["DEPT_ID", "WEEKDAY"]].astype(str).values).all()

print(f"{len(series):,} series de la semana del {inicio.date()} servidas por la version {api.version_modelo}")
print(f"features del servicio = tabla de entrenamiento en {len(comunes):,} filas: diferencia maxima {dif}, "
      f"categoricas iguales: {bool(cat_iguales)}")
print(cliente.get("/metricas").json())

if api.monitor is not None:
    print("deriva:", cliente.get("/deriva").json())