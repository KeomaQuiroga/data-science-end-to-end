import logging
from pathlib import Path

import mlflow

PROYECTO = Path(__file__).resolve().parent.parent
EXPERIMENTO = "m5-forecast-pipeline"        # el mismo nombre del experimento de la Semana 11
NOMBRE = "m5-forecast-pipeline"     # el modelo en el registro
ALIAS = "produccion"


def configurar():
    logging.getLogger("mlflow").setLevel(logging.ERROR)
    mlflow.set_tracking_uri(f"sqlite:///{PROYECTO / 'mlflow.db'}")
    if mlflow.get_experiment_by_name(EXPERIMENTO) is None:
        mlflow.create_experiment(EXPERIMENTO, artifact_location=(PROYECTO / "mlruns").as_uri())
    mlflow.set_experiment(EXPERIMENTO)