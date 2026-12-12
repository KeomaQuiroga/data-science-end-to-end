import json

import numpy as np

MINIMO = 0.0001


def proporciones_numericas(valores, cortes):
    validos = [v for v in valores if v is not None and not np.isnan(v)]
    if not validos:
        return np.zeros(len(cortes) + 1)
    conteo, _ = np.histogram(validos, bins=[-np.inf] + list(cortes) + [np.inf])
    return conteo / len(validos)

def psi(referencia, actual):
    r = np.clip(np.asarray(referencia, dtype=float), MINIMO, None)
    a = np.clip(np.asarray(actual, dtype=float), MINIMO, None)
    return float(np.sum((a - r) * np.log(a / r)))

class MonitorDeDeriva:
    def __init__(self, referencia, ventana=None, umbral=None):
        self.referencia = referencia["features"]
        self.ventana = int(ventana or referencia["ventana"])
        self.umbral = float(umbral or referencia["umbral"])
        self.valores = {nombre: [] for nombre in self.referencia}

    @classmethod
    def desde_archivo(cls, ruta):
        with open(ruta) as f:
            return cls(json.load(f))

    def registrar(self, fila):
        for nombre, lista in self.valores.items():
            v = fila.get(nombre)
            lista.append(None if v is None else float(v))
            del lista[:-self.ventana]

    def registrar_lote(self, columnas):
        for nombre, lista in self.valores.items():
            lista.extend(None if v is None or v != v else float(v) for v in columnas[nombre])
            del lista[:-self.ventana]

    def estado(self):
        n = len(next(iter(self.valores.values()), []))
        if n == 0:
            return {"filas_en_ventana": 0, "ventana": self.ventana, "umbral": self.umbral, "psi": {}, "alerta": False}
        valores_psi = {nombre: round(psi(ref["proporciones"], proporciones_numericas(self.valores[nombre], ref["cortes"])), 4)
                       for nombre, ref in self.referencia.items()}
        llena = n >= self.ventana
        return {"filas_en_ventana": n, "ventana": self.ventana, "umbral": self.umbral, "psi": valores_psi,
                "alerta": bool(llena and any(v > self.umbral for v in valores_psi.values()))}