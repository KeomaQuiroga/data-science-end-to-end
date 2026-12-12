import hashlib
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, RegressorMixin
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

# el archivo con las 2 features agregadas
ARCHIVO = Path(__file__).resolve().parent.parent / "data" / "processed" / "proyecto_features.csv"
OBJETIVO = "UNITS"
DIAS_PRUEBA = 7     # ultimos 7 dias = prueba

NUMERICAS = ["SELL_PRICE", "unidades_hace_7d"]
CATEGORICAS = ["DEPT_ID", "STORE_ID", "WEEKDAY", "EVENT_TYPE_1"]
YA_LISTAS = ["IS_SNAP", "IS_WEEKEND", "IS_EVENT_DAY", "es_snap_comida"]
COLUMNAS = NUMERICAS + CATEGORICAS + YA_LISTAS
BINARIAS = ["IS_SNAP", "IS_WEEKEND", "IS_EVENT_DAY"]

# metrica de negocio
COSTO_FALTANTE = 1.0
COSTO_SOBRANTE = 0.2

def completar_columnas(datos):
    datos = datos.copy()
    fecha = pd.to_datetime(datos["DATE"])
    datos["DEPT_ID"] = datos["ITEM_ID"].str.rsplit("_", n=1).str[0]     # FOODS_3_090 -> FOODS_3
    datos["CAT_ID"] = datos["ITEM_ID"].str.split("_").str[0]        # FOODS_3_090 -> FOODS
    datos["WEEKDAY"] = fecha.dt.day_name()
    datos["IS_WEEKEND"] = fecha.dt.dayofweek >= 5       # sabado y domingo
    datos["IS_EVENT_DAY"] = datos["EVENT_TYPE_1"].notna()
    return datos

def agregar_features(datos):
    datos = datos.copy()
    datos["DATE"] = pd.to_datetime(datos["DATE"])
    hace7d = datos[["ITEM_ID", "STORE_ID", "DATE", OBJETIVO]].copy()
    hace7d["DATE"] = hace7d["DATE"] + pd.Timedelta(days=7)
    hace7d = hace7d.rename(columns={OBJETIVO: "unidades_hace_7d"})
    datos = datos.merge(hace7d, on=["ITEM_ID", "STORE_ID", "DATE"], how="left")
    datos["es_snap_comida"] = ((datos["IS_SNAP"].astype(bool)) & (datos["CAT_ID"] == "FOODS")).astype(int)
    return datos

def huella(ruta=ARCHIVO):
    h = hashlib.sha256()
    with open(ruta, "rb") as f:
        for bloque in iter(lambda: f.read(1 << 20), b""):
            h.update(bloque)
    return h.hexdigest()

# binarizar true/false
def binarizar(datos):
    datos = datos.copy()
    for col in BINARIAS:
        datos[col] = datos[col].astype(int)
    return datos

# binarizar
def cargar_datos(ruta=ARCHIVO):
    datos = binarizar(pd.read_csv(ruta, parse_dates=["DATE"], dtype={"EVENT_TYPE_1": str}))

    # ordenamos por fecha para la division
    return datos.sort_values(["DATE", "STORE_ID", "ITEM_ID"]).reset_index(drop=True)

# leer y dividir por fecha
def cargar_y_dividir(ruta=ARCHIVO):
    return dividir(cargar_datos(ruta))

# division por fecha
def dividir(datos):
    X = datos[COLUMNAS]
    y = datos[OBJETIVO]

    fechas = datos["DATE"].unique()
    corte = pd.Timestamp(fechas[-DIAS_PRUEBA])
    n_prueba = int((datos["DATE"] >= corte).sum())
    X_ent, X_prueba, y_ent, y_prueba = train_test_split(X, y, test_size=n_prueba, shuffle=False)

    fechas_ent = datos.loc[X_ent.index, "DATE"]
    fechas_prueba = datos.loc[X_prueba.index, "DATE"]
    division = {
        "division": "por_fecha",
        "fecha_corte": str(corte.date()),
        "entrenamiento_desde": str(fechas_ent.min().date()),
        "entrenamiento_hasta": str(fechas_ent.max().date()),
        "prueba_desde": str(fechas_prueba.min().date()),
        "prueba_hasta": str(fechas_prueba.max().date()),
        "filas_entrenamiento": len(X_ent),
        "filas_prueba": len(X_prueba),
    }
    return X_ent, X_prueba, y_ent, y_prueba, division


def nueva_preparacion():
    return ColumnTransformer([
        ("numericas", Pipeline([
            ("imputar", SimpleImputer(strategy="median")),
            ("escalar", StandardScaler()),
        ]), NUMERICAS),
        ("categoricas", Pipeline([
            ("imputar", SimpleImputer(strategy="constant", fill_value="no_event",
                                      keep_empty_features=True)),
            ("codificar", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]), CATEGORICAS),
        ("ya_listas", "passthrough", YA_LISTAS),
    ])

# baseline
class NaiveEstacional(BaseEstimator, RegressorMixin):
    def __init__(self, columna="unidades_hace_7d"):
        self.columna = columna

    def fit(self, X, y=None):
        self.columna_ = self.columna
        return self

    def predict(self, X):
        return X[self.columna].fillna(0).to_numpy()

# modelo final
def nuevo_modelo(n_estimators=50, min_samples_leaf=1, max_depth=None):
    return Pipeline([
        ("preparacion", nueva_preparacion()),
        ("modelo", RandomForestRegressor(n_estimators=n_estimators, max_samples=0.3,
                                         min_samples_leaf=min_samples_leaf, max_depth=max_depth,
                                         n_jobs=-1, random_state=42)),
    ])

# suma de errores absolutos / suma de unidades reales
def wape(real, pred):
    real, pred = np.asarray(real, float), np.asarray(pred, float)
    return np.abs(real - pred).sum() / real.sum()

def costo_relativo(real, pred, precio):
    real, pred = np.asarray(real, float), np.asarray(pred, float)
    precio = np.nan_to_num(np.asarray(precio, float))
    faltante = np.clip(real - pred, 0, None)
    sobrante = np.clip(pred - real, 0, None)
    costo = (precio * (COSTO_FALTANTE * faltante + COSTO_SOBRANTE * sobrante)).sum()
    return costo / (precio * real).sum()


def sesgo(real, pred):
    """(pronosticado - real) / real: negativo = el modelo se queda corto."""
    real, pred = np.asarray(real, float), np.asarray(pred, float)
    return (pred.sum() - real.sum()) / real.sum()


def metricas(real, pred, precio):
    return {"wape": wape(real, pred), "costo_relativo": costo_relativo(real, pred, precio),
            "sesgo": sesgo(real, pred)}

if __name__ == "__main__":
    X_ent, X_prueba, y_ent, y_prueba, division = cargar_y_dividir()
    print(f"Entrenamiento: {division['entrenamiento_desde']} a {division['entrenamiento_hasta']}")
    print(f"Prueba: {division['prueba_desde']} a {division['prueba_hasta']}")

    preparacion = nueva_preparacion()
    X_ent_listo = preparacion.fit_transform(X_ent)
    X_prueba_listo = preparacion.transform(X_prueba)
    print("Entrenamiento:", X_ent_listo.shape)
    print("Prueba:", X_prueba_listo.shape)
    print(list(preparacion.get_feature_names_out()))
    print("Huella de los datos (SHA-256):", huella())