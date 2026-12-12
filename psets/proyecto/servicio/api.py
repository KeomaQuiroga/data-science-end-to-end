import json
import os
import time
import uuid
from datetime import date, datetime, timedelta
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException, Request
from pydantic import BaseModel, Field, field_validator

from modelado.pipeline_proyecto import COLUMNAS, OBJETIVO, agregar_features, binarizar, completar_columnas
from servicio.deriva import MonitorDeDeriva

AQUI = Path(__file__).resolve().parent
RUTA_MODELO = os.environ.get("RUTA_MODELO", str(AQUI / "modelo.joblib"))
RUTA_VERSION = os.environ.get("RUTA_VERSION", str(AQUI / "modelo_version.txt"))
RUTA_REFERENCIA = os.environ.get("RUTA_REFERENCIA", str(AQUI / "referencia_deriva.json"))
RUTA_REGISTRO = os.environ.get("RUTA_REGISTRO", str(AQUI.parent / "monitoreo" / "predicciones.jsonl"))

TIENDAS = {"CA_1", "CA_2", "CA_3", "CA_4", "TX_1", "TX_2", "TX_3", "WI_1", "WI_2", "WI_3"}
EVENTOS = {"Cultural", "National", "Religious", "Sporting"}
DIAS = 7

modelo, version_modelo = None, None
if os.path.exists(RUTA_MODELO):
    modelo = joblib.load(RUTA_MODELO)
    version_modelo = Path(RUTA_VERSION).read_text().strip()
monitor = MonitorDeDeriva.desde_archivo(RUTA_REFERENCIA) if os.path.exists(RUTA_REFERENCIA) else None


class Metricas:
    def __init__(self):
        self.latencias_ms, self.codigos = [], []

    def registrar(self, latencia_ms, codigo):
        self.latencias_ms.append(latencia_ms)
        self.codigos.append(codigo)

    def resumen(self):
        hay = len(self.latencias_ms) > 0
        return {
            "peticiones": len(self.codigos),
            "errores_validacion": sum(1 for c in self.codigos if c == 422),
            "errores_servidor": sum(1 for c in self.codigos if c >= 500),
            "latencia_p50_ms": round(float(np.percentile(self.latencias_ms, 50)), 2) if hay else None,
            "latencia_p95_ms": round(float(np.percentile(self.latencias_ms, 95)), 2) if hay else None,
        }


metricas = Metricas()
app = FastAPI(title="Pronostico semanal M5")


@app.middleware("http")
async def medir(request: Request, call_next):
    if request.url.path != "/predecir":
        return await call_next(request)
    inicio = time.perf_counter()
    try:
        respuesta = await call_next(request)
        codigo = respuesta.status_code
    except Exception:
        metricas.registrar((time.perf_counter() - inicio) * 1000, 500)
        raise
    metricas.registrar((time.perf_counter() - inicio) * 1000, codigo)
    return respuesta


class Dia(BaseModel):
    sell_price: float | None = Field(default=None, gt=0)
    event_type_1: str | None = None
    is_snap: bool = False

    @field_validator("event_type_1")
    @classmethod
    def evento_conocido(cls, v):
        if v is not None and v not in EVENTOS:
            raise ValueError(f"evento desconocido; use uno de {sorted(EVENTOS)} o null")
        return v


class Serie(BaseModel):
    item_id: str = Field(pattern=r"^(FOODS|HOBBIES|HOUSEHOLD)_\d+_\d{3}$")
    store_id: str
    ventas_previas: list[float | None] = Field(min_length=DIAS, max_length=DIAS)        # dias -7 a -1
    dias: list[Dia] = Field(min_length=DIAS, max_length=DIAS)       # dias 0 a 6

    @field_validator("store_id")
    @classmethod
    def tienda_conocida(cls, v):
        if v not in TIENDAS:
            raise ValueError(f"tienda desconocida; use una de {sorted(TIENDAS)}")
        return v

    @field_validator("ventas_previas")
    @classmethod
    def ventas_no_negativas(cls, v):
        if any(x is not None and x < 0 for x in v):
            raise ValueError("las ventas no pueden ser negativas")
        return v


class Peticion(BaseModel):
    fecha_inicio: date      # primer dia a pronosticar
    series: list[Serie] = Field(min_length=1)


def tabla_diaria(peticion):
    filas = []
    for s in peticion.series:
        for k, v in enumerate(s.ventas_previas):
            filas.append({"ITEM_ID": s.item_id, "STORE_ID": s.store_id, OBJETIVO: v, "SELL_PRICE": np.nan,
                          "EVENT_TYPE_1": None, "IS_SNAP": False,
                          "DATE": peticion.fecha_inicio - timedelta(days=DIAS - k)})
        for k, d in enumerate(s.dias):
            filas.append({"ITEM_ID": s.item_id, "STORE_ID": s.store_id, OBJETIVO: np.nan,
                          "SELL_PRICE": np.nan if d.sell_price is None else d.sell_price,
                          "EVENT_TYPE_1": d.event_type_1, "IS_SNAP": d.is_snap,
                          "DATE": peticion.fecha_inicio + timedelta(days=k)})
    return pd.DataFrame(filas)


def calcular_features(peticion):
    datos = agregar_features(completar_columnas(tabla_diaria(peticion)))
    datos = binarizar(datos[datos["DATE"] >= pd.Timestamp(peticion.fecha_inicio)])
    return datos.reset_index(drop=True)


@app.get("/salud")
def salud():
    return {"estado": "ok", "modelo_cargado": modelo is not None, "version_modelo": version_modelo}


@app.get("/metricas")
def ver_metricas():
    return metricas.resumen()


@app.get("/deriva")
def ver_deriva():
    if monitor is None:
        raise HTTPException(503, "no hay referencia de deriva (corre python -m monitoreo.deriva_proyecto)")
    return monitor.estado()


@app.post("/predecir")
def predecir(peticion: Peticion):
    if modelo is None:
        raise HTTPException(503, "no hay modelo cargado (corre python -m servicio.exportar_modelo)")
    claves = [(s.item_id, s.store_id) for s in peticion.series]
    if len(set(claves)) != len(claves):
        raise HTTPException(422, "hay series repetidas en la peticion")

    datos = calcular_features(peticion)
    datos["pred"] = np.clip(modelo.predict(datos[COLUMNAS]), 0, None)

    momento = datetime.now().isoformat()
    respuesta, lineas = [], []
    for (item, tienda), grupo in datos.groupby(["ITEM_ID", "STORE_ID"], sort=False):
        por_dia = [round(float(x), 3) for x in grupo["pred"]]
        id_prediccion = uuid.uuid4().hex
        respuesta.append({"id_prediccion": id_prediccion, "item_id": item, "store_id": tienda,
                          "unidades_por_dia": por_dia, "unidades_semana": round(sum(por_dia), 2)})
        
        # guardar
        lineas.append(json.dumps({
            "id_prediccion": id_prediccion, "momento": momento, "version_modelo": version_modelo,
            "fecha_inicio": str(peticion.fecha_inicio), "item_id": item, "store_id": tienda,
            "fechas": [str(d.date()) for d in grupo["DATE"]],
            "unidades_hace_7d": [None if pd.isna(x) else float(x) for x in grupo["unidades_hace_7d"]],
            "sell_price": [None if pd.isna(x) else float(x) for x in grupo["SELL_PRICE"]],
            "is_snap": grupo["IS_SNAP"].tolist(), "event_type_1": grupo["EVENT_TYPE_1"].where(grupo["EVENT_TYPE_1"].notna(), None).tolist(),
            "unidades_por_dia": por_dia,
        }))

    if monitor is not None:
        monitor.registrar_lote({c: datos[c].tolist() for c in monitor.referencia})
    Path(RUTA_REGISTRO).parent.mkdir(parents=True, exist_ok=True)
    with open(RUTA_REGISTRO, "a") as f:
        f.write("\n".join(lineas) + "\n")
    return {"version_modelo": version_modelo, "fecha_inicio": str(peticion.fecha_inicio), "predicciones": respuesta}
