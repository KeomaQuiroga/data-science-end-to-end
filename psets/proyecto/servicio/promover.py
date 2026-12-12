import getpass
import sys
from datetime import datetime

from mlflow import MlflowClient

from servicio.mlflow_proyecto import ALIAS, NOMBRE, configurar

version = sys.argv[1]
motivo = sys.argv[2] if len(sys.argv) > 2 else "sin motivo escrito"

configurar()
cliente = MlflowClient()
try:
    anterior = cliente.get_model_version_by_alias(NOMBRE, ALIAS).version
except Exception:       # todavia no hay ninguna version en produccion
    anterior = None

cliente.set_registered_model_alias(NOMBRE, ALIAS, version)
cliente.set_model_version_tag(NOMBRE, version, "promovida",
                              f"{datetime.now():%Y-%m-%d %H:%M} por {getpass.getuser()}: {motivo}")
if anterior and anterior != version:
    cliente.set_model_version_tag(NOMBRE, anterior, "retirada_de_produccion",
                                  f"{datetime.now():%Y-%m-%d %H:%M}: reemplazada por la version {version}")

actual = cliente.get_model_version_by_alias(NOMBRE, ALIAS)
wape = cliente.get_run(actual.run_id).data.metrics["wape_prueba"]
print(f"{NOMBRE}@{ALIAS}: version {anterior} -> {actual.version} "
      f"(corrida {actual.run_id[:12]}, WAPE de prueba {wape:.4f})")