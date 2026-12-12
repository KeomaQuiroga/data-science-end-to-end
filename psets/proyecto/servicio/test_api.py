import json

import pandas as pd
import pytest
from fastapi.testclient import TestClient
from sklearn.dummy import DummyRegressor

from modelado.pipeline_proyecto import COLUMNAS, agregar_features, binarizar, nueva_preparacion
from servicio import api
from servicio.deriva import MonitorDeDeriva


def peticion(**cambios):
    serie = {"item_id": "FOODS_3_090", "store_id": "CA_3", "ventas_previas": [3, 0, 5, 2, 4, 6, 1],
             "dias": [{"sell_price": 1.25, "event_type_1": None, "is_snap": k < 3} for k in range(7)]}
    serie.update(cambios)
    return {"fecha_inicio": "2016-05-16", "series": [serie]}


class ModeloRoto:
    def predict(self, X):
        raise RuntimeError("el modelo fallo")


@pytest.fixture
def cliente(tmp_path, monkeypatch):
    X = pd.DataFrame({c: [0] for c in COLUMNAS})
    monkeypatch.setattr(api, "modelo", DummyRegressor(constant=2.5, strategy="constant").fit(X, [2.5]))
    monkeypatch.setattr(api, "version_modelo", "7")
    monkeypatch.setattr(api, "RUTA_REGISTRO", str(tmp_path / "predicciones.jsonl"))
    monkeypatch.setattr(api, "metricas", api.Metricas())
    monkeypatch.setattr(api, "monitor", None)
    return TestClient(api.app, raise_server_exceptions=False)


def test_salud_dice_la_version(cliente):
    assert cliente.get("/salud").json() == {"estado": "ok", "modelo_cargado": True, "version_modelo": "7"}


def test_una_prediccion_valida_trae_la_version(cliente):
    r = cliente.post("/predecir", json=peticion())
    assert r.status_code == 200
    cuerpo = r.json()
    assert cuerpo["version_modelo"] == "7"
    p = cuerpo["predicciones"][0]
    assert p["unidades_por_dia"] == [2.5] * 7
    assert p["unidades_semana"] == 17.5


@pytest.mark.parametrize("cambio", [
    {"ventas_previas": [1, 2, 3, 4, 5, 6]},     # faltan dias de historia
    {"ventas_previas": [1, 2, 3, -4, 5, 6, 7]},     # venta negativa
    {"store_id": "NY_1"},       # tienda que no existe
    {"item_id": "COMIDA_1"},        # id con otro formato
    {"dias": [{"sell_price": 1.0, "event_type_1": "Fiesta"}] * 7},      # evento desconocido
    {"dias": [{"sell_price": -1.0}] * 7},       # precio negativo
])
def test_entradas_invalidas_reciben_422(cliente, cambio):
    assert cliente.post("/predecir", json=peticion(**cambio)).status_code == 422


def test_series_repetidas_reciben_422(cliente):
    p = peticion()
    p["series"] = p["series"] * 2
    assert cliente.post("/predecir", json=p).status_code == 422


def test_el_servicio_calcula_las_features_igual_que_el_entrenamiento():
    """La misma semana, por los dos caminos: la tabla de la OBT (entrenamiento) y la peticion (servicio)."""
    fechas = pd.date_range("2016-05-09", periods=14)
    obt = pd.DataFrame({
        "ITEM_ID": "FOODS_3_090", "STORE_ID": "CA_3", "DEPT_ID": "FOODS_3", "CAT_ID": "FOODS", "DATE": fechas,
        "UNITS": [3, 0, 5, 2, 4, 6, 1] + [9] * 7, "SELL_PRICE": 1.25,
        "WEEKDAY": fechas.day_name(), "IS_WEEKEND": fechas.dayofweek >= 5,
        "EVENT_TYPE_1": [float("nan")] * 10 + ["Cultural"] + [float("nan")] * 3,     # como lo lee read_csv
        "IS_EVENT_DAY": [False] * 10 + [True] + [False] * 3, "IS_SNAP": [False] * 7 + [True] * 3 + [False] * 4,
    })
    entrenamiento = binarizar(agregar_features(obt).iloc[7:]).reset_index(drop=True)

    p = peticion(dias=[{"sell_price": 1.25, "event_type_1": "Cultural" if k == 3 else None, "is_snap": k < 3}
                       for k in range(7)])
    servicio = api.calcular_features(api.Peticion(**p))
    pd.testing.assert_frame_equal(servicio[COLUMNAS], entrenamiento[COLUMNAS], check_dtype=False)

    prep = nueva_preparacion().fit(entrenamiento[COLUMNAS])
    assert (prep.transform(servicio[COLUMNAS]) == prep.transform(entrenamiento[COLUMNAS])).all()
    assert servicio["unidades_hace_7d"].tolist() == [3, 0, 5, 2, 4, 6, 1]


def test_cada_prediccion_queda_registrada(cliente):
    r = cliente.post("/predecir", json=peticion())
    lineas = open(api.RUTA_REGISTRO).read().splitlines()
    assert len(lineas) == 1
    registro = json.loads(lineas[0])
    assert registro["id_prediccion"] == r.json()["predicciones"][0]["id_prediccion"]
    assert registro["version_modelo"] == "7"
    assert (registro["item_id"], registro["store_id"]) == ("FOODS_3_090", "CA_3")       # para unir con la verdad
    assert registro["fechas"][0] == "2016-05-16" and len(registro["fechas"]) == 7
    assert registro["unidades_hace_7d"] == [3, 0, 5, 2, 4, 6, 1]


def test_metricas_separan_errores_de_validacion_y_de_servidor(cliente, monkeypatch):
    cliente.post("/predecir", json=peticion())
    cliente.post("/predecir", json=peticion(store_id="NY_1"))
    monkeypatch.setattr(api, "modelo", ModeloRoto())
    assert cliente.post("/predecir", json=peticion()).status_code == 500
    m = cliente.get("/metricas").json()
    assert (m["peticiones"], m["errores_validacion"], m["errores_servidor"]) == (3, 1, 1)
    assert m["latencia_p50_ms"] > 0


REFERENCIA = {"ventana": 70, "umbral": 0.2, "features": {
    "SELL_PRICE": {"cortes": [1, 2, 3], "proporciones": [0.25, 0.25, 0.25, 0.25]},
    "unidades_hace_7d": {"cortes": [0.5, 2, 5], "proporciones": [0.4, 0.3, 0.2, 0.1]}}}


def test_la_alerta_de_deriva_se_enciende_con_una_ventana_alejada(cliente, monkeypatch):
    monkeypatch.setattr(api, "monitor", MonitorDeDeriva(REFERENCIA))
    lejos = peticion(ventas_previas=[50] * 7, dias=[{"sell_price": 9.0}] * 7)
    for k in range(10):     # 10 series x 7 dias = 70 filas
        lejos["series"][0]["item_id"] = f"FOODS_3_{k:03d}"
        cliente.post("/predecir", json=lejos)
    estado = cliente.get("/deriva").json()
    assert estado["filas_en_ventana"] == 70
    assert estado["alerta"] is True and estado["psi"]["SELL_PRICE"] > 0.2


def test_sin_alerta_si_la_ventana_se_parece_a_la_referencia():
    monitor = MonitorDeDeriva(REFERENCIA)
    precios = [0.5] * 18 + [1.5] * 17 + [2.5] * 18 + [3.5] * 17     # ~25 % en cada casilla
    ventas = [0] * 28 + [1] * 21 + [3] * 14 + [9] * 7       # 40/30/20/10 %
    for precio, venta in zip(precios, ventas):
        monitor.registrar({"SELL_PRICE": precio, "unidades_hace_7d": venta})
    assert monitor.estado()["alerta"] is False
