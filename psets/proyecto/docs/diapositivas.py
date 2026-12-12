"""Genera docs/resultados_tecnico.pdf y docs/resultados_ejecutivo.pdf: una diapositiva de texto cada uno.

    cd psets/proyecto
    python docs/diapositivas.py
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

DOCS = Path(__file__).resolve().parent


def diapositiva(archivo, titulo, lineas):
    fig = plt.figure(figsize=(13.33, 7.5))
    fig.text(0.05, 0.92, titulo, fontsize=17, weight="bold", va="top")
    fig.text(0.05, 0.80, "\n".join(lineas), fontsize=13, va="top", linespacing=1.6)
    fig.savefig(DOCS / archivo, format="pdf")
    plt.close(fig)


diapositiva("resultados_tecnico.pdf", "Pronóstico diario M5: Random Forest, WAPE 0,839 frente a 0,900 del naive", [
    "Datos: 30.490 series (producto x tienda), unidades por día. Entrenamiento 20-abr a 15-may-2016, prueba 16 a 22-may.",
    "Línea base: naive estacional (lo vendido hace 7 días). Modelo: Random Forest, 50 árboles, 30 % de filas por árbol.",
    "Prueba:  WAPE 0,839 vs 0,900  ·  costo asimétrico (faltante x1, sobrante x0,2) 0,527 vs 0,542  ·  sesgo +3,2 %.",
    "Validación (Semana 11): temporal, 3 pliegues de 4 días: WAPE 0,839 ± 0,044 (naive 0,870 ± 0,058).",
    "   Al azar daba ± 0,001: esconde la variación entre días. La red neuronal: 1,043 en temporal.",
    "Monitoreo (Semanas 13-14): versión 1 en producción, versión 2 (hojas de 200) en sombra: 0,839 vs 0,850.",
    "   El servicio calcula la misma entrada que el entrenamiento en las 213.430 filas. Gana al naive los 7 días.",
    "   Deriva (PSI, ventana = lote semanal, umbral 0,02): precios +15 % → 0,174; ventas +30 % → 0,048; competidor → 0,0025.",
    "Limitaciones: la verdad son ventas, no demanda (quiebres de stock); la deriva conceptual no se ve en el PSI;",
    "   se queda corto en series que vendieron 0 hace 7 días (sesgo −7,7 %); Wisconsin sobreestima (+11,1 %);",
    "   una sola semana de prueba y sin días SNAP; contenedor sin probar.",
])

diapositiva("resultados_ejecutivo.pdf", "El pronóstico nuevo reduce en 45.000 USD por semana el producto que sobra", [
    "Resultado (semana de prueba, todos los productos de las 10 tiendas):",
    "   Producto de más en la góndola: 450.600 USD por semana, frente a 495.900 con el método actual (−45.400 USD).",
    "   Ventas que no se alcanzaron a cubrir: 5.900 USD menos por semana.",
    "   Fue mejor que el método actual los 7 días de la semana probada.",
    "",
    "Recomendamos: usarlo para el pedido de cada sábado. Si dos semanas seguidas resulta peor que el método actual,",
    "   se reentrena; si son cuatro, se vuelve al método actual, que sigue disponible el mismo día.",
    "",
    "Necesitamos: que las ventas de la semana lleguen completas el sábado temprano, una persona de planificación",
    "   que apruebe cada versión nueva, y unas semanas más de prueba (hoy solo hay una).",
    "",
    "Qué no hace: no ve la demanda que no se vendió: si un producto se agota, cree que se vende menos y pide menos.",
    "   No anticipa un competidor nuevo: se nota una semana después. En Wisconsin tiende a pedir de más.",
])
print("ok")