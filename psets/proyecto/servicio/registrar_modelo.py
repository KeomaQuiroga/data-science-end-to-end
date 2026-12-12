import argparse
import time

import mlflow
import mlflow.sklearn
from mlflow.models import infer_signature

from modelado.pipeline_proyecto import ARCHIVO, cargar_y_dividir, huella, metricas, nuevo_modelo
from servicio.mlflow_proyecto import NOMBRE, configurar

parser = argparse.ArgumentParser()
parser.add_argument("--n_estimators", type=int, default=50)
parser.add_argument("--min_samples_leaf", type=int, default=1)
parser.add_argument("--max_depth", type=int, default=None)
args = parser.parse_args()

configurar()
X_ent, X_prueba, y_ent, y_prueba, division = cargar_y_dividir()
modelo = nuevo_modelo(args.n_estimators, args.min_samples_leaf, args.max_depth)

nombre = f"rf-{args.n_estimators}-hoja{args.min_samples_leaf}"
with mlflow.start_run(run_name=nombre) as corrida:
    inicio = time.perf_counter()
    modelo.fit(X_ent, y_ent)
    segundos = time.perf_counter() - inicio

    m_ent = metricas(y_ent, modelo.predict(X_ent), X_ent["SELL_PRICE"])
    m_prueba = metricas(y_prueba, modelo.predict(X_prueba), X_prueba["SELL_PRICE"])

    mlflow.set_tags({"familia": "ensamblaje", "metrica": "WAPE"})
    mlflow.log_params(modelo.named_steps["modelo"].get_params())
    mlflow.log_params(division)
    mlflow.log_params({"datos_archivo": ARCHIVO.name, "datos_sha256": huella()})
    mlflow.log_metrics({"wape_entrenamiento": m_ent["wape"], "wape_prueba": m_prueba["wape"],
                        "costo_relativo_prueba": m_prueba["costo_relativo"],
                        "sesgo_prueba": m_prueba["sesgo"], "segundos_entrenamiento": segundos})
    
    info = mlflow.sklearn.log_model(modelo, "modelo", registered_model_name=NOMBRE,
                                    signature=infer_signature(X_ent.head(100), y_ent.head(100)))

print(f"Version {info.registered_model_version} de {NOMBRE} (corrida {corrida.info.run_id}): {nombre}")
print(f"  prueba: WAPE {m_prueba['wape']:.4f} | costo relativo {m_prueba['costo_relativo']:.4f} | "
      f"sesgo {m_prueba['sesgo']:+.4f} | entrenamiento WAPE {m_ent['wape']:.4f} | {segundos:.0f} s")