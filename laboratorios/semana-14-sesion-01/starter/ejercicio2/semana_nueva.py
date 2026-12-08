# Semana con deriva que no vel el monitor

import json

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error

from deriva import MonitorDeDeriva
from preparacion_taxis import CATEGORICAS, NUMERICAS, YA_LISTAS, dividir

modelo = joblib.load("modelo_tarifa.joblib")
with open("referencia_deriva.json") as archivo:
    referencia = json.load(archivo)
COLUMNAS = NUMERICAS + YA_LISTAS + CATEGORICAS

# los viajes de prueba con su tarifa real
viajes = pd.read_csv("viajes_features.csv")
_, X_prueba, _, _ = dividir(viajes)
prueba = viajes.loc[X_prueba.index]


def medir(semana):
    """PSI, alerta y MAE de una semana de 300 viajes."""
    monitor = MonitorDeDeriva(referencia)
    for viaje in semana.to_dict("records"):
        distancia = None if pd.isna(viaje["distancia_km"]) else viaje["distancia_km"]
        monitor.registrar({"distancia_km": distancia, "zona_origen": viaje["zona_origen"]})
    estado = monitor.estado()
    mae = mean_absolute_error(semana["tarifa"], modelo.predict(semana[COLUMNAS]))
    return estado["psi"]["distancia_km"], estado["psi"]["zona_origen"], estado["alerta"], mae


# 1. La app deja de mandar distancia_km en una parte de los viajes
print("Faltantes de distancia en entrenamiento:", round(viajes["distancia_km"].isna().mean(), 3))
for fraccion in [0.0, 0.5, 0.9]:
    resultados = []
    for semilla in range(20):
        semana = prueba.sample(300, replace=True, random_state=semilla).copy()
        sin_distancia = np.random.default_rng(semilla).random(300) < fraccion
        semana.loc[sin_distancia, "distancia_km"] = np.nan
        resultados.append(medir(semana))
    r = np.array(resultados, dtype=float)
    print(f"{fraccion:.0%} sin distancia: PSI distancia {r[:, 0].mean():.3f}, PSI zona {r[:, 1].mean():.3f}, "
          f"alertas {int(r[:, 2].sum())}/20, MAE {r[:, 3].mean():.2f}")

# 2. Cambia algo que el monitor no mira, pero que no deberia danar al modelo
for nombre, filtro in [("todos pagan en efectivo", prueba["metodo_pago"] == "efectivo"),
                       ("todos en hora pico", prueba["es_hora_pico"] == 1)]:
    semana = prueba[filtro].sample(300, replace=True, random_state=0)
    psi_d, psi_z, alerta, mae = medir(semana)
    print(f"{nombre}: PSI distancia {psi_d:.3f}, PSI zona {psi_z:.3f}, alerta {alerta}, MAE {mae:.2f}")