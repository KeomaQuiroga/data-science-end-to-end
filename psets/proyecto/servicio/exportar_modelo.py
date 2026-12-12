import argparse
from pathlib import Path

import joblib
import mlflow.sklearn
from mlflow import MlflowClient

from servicio.mlflow_proyecto import ALIAS, NOMBRE, configurar

AQUI = Path(__file__).resolve().parent
parser = argparse.ArgumentParser()
parser.add_argument("--run_id")
parser.add_argument("--version")
parser.add_argument("--salida", default=str(AQUI / "modelo.joblib"))
args = parser.parse_args()

configurar()
if args.run_id:
    uri, version = f"runs:/{args.run_id}/modelo", f"run-{args.run_id[:12]}"
elif args.version:
    uri, version = f"models:/{NOMBRE}/{args.version}", args.version
else:
    version = str(MlflowClient().get_model_version_by_alias(NOMBRE, ALIAS).version)
    uri = f"models:/{NOMBRE}@{ALIAS}"

salida = Path(args.salida)
joblib.dump(mlflow.sklearn.load_model(uri), salida, compress=3)
salida.with_name(salida.stem.replace("modelo", "modelo_version") + ".txt").write_text(version + "\n")
print(f"Exportado {uri} -> {salida} ({salida.stat().st_size / 1e6:.0f} MB), version {version}")