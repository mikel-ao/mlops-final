"""API de predicción (práctica final): sirve nyc-taxi-prediction@best y apunta cada
predicción en PostgreSQL (base monitoring) para poder vigilar el modelo.

  GET  /health   -> estado y versión cargada
  POST /predict  -> {"PULocationID": 43, "DOLocationID": 151} -> duración en minutos
  POST /reload   -> vuelve a resolver @best en MLflow y carga esa versión
"""
import os
from contextlib import asynccontextmanager

import mlflow
import mlflow.sklearn
import psycopg2
from fastapi import FastAPI, HTTPException
from mlflow import MlflowClient
from pydantic import BaseModel, Field

TRACKING_URI = os.environ.get("MLFLOW_TRACKING_URI", "http://127.0.0.1:5000")
MODEL_NAME = os.environ.get("MODEL_NAME", "nyc-taxi-prediction")
MODEL_ALIAS = os.environ.get("MODEL_ALIAS", "best")
MONITORING_DB_URI = os.environ.get("MONITORING_DB_URI", "")   # vacío = no guardar

state: dict = {}


def load_model() -> None:
    mlflow.set_tracking_uri(TRACKING_URI)
    version = MlflowClient().get_model_version_by_alias(MODEL_NAME, MODEL_ALIAS)
    state["model"] = mlflow.sklearn.load_model(f"models:/{MODEL_NAME}/{version.version}")
    state["version"] = version.version
    state.pop("error", None)
    print(f"Cargado {MODEL_NAME}@{MODEL_ALIAS} -> versión {version.version}")


def log_prediction(row: tuple) -> None:
    """Guarda la predicción. Si la base de datos falla, la API sigue respondiendo."""
    if not MONITORING_DB_URI:
        return
    try:
        conn = state.get("db")
        if conn is None or conn.closed:
            conn = psycopg2.connect(MONITORING_DB_URI)
            conn.autocommit = True
            state["db"] = conn
        with conn.cursor() as cur:
            cur.execute("""INSERT INTO predictions (month, ride_id, pu_location_id,
                           do_location_id, prediction, model_version)
                           VALUES (%s, %s, %s, %s, %s, %s)""", row)
    except Exception as exc:
        state["db"] = None
        print(f"No se pudo guardar la predicción: {exc}")


@asynccontextmanager
async def lifespan(app: FastAPI):
    try:
        load_model()
    except Exception as exc:       # sin @best todavía (primer arranque): la API arranca igual
        state["error"] = str(exc)
        print(f"Sin modelo al arrancar: {exc}")
    yield
    if state.get("db"):
        state["db"].close()


app = FastAPI(title="NYC taxi: duración del trayecto", version="2.0", lifespan=lifespan)


class Ride(BaseModel):
    PULocationID: int = Field(..., ge=1, le=265, examples=[43])
    DOLocationID: int = Field(..., ge=1, le=265, examples=[151])
    ride_id: str | None = Field(None, description="Identificador del viaje (para unir con la duración real)")
    month: str | None = Field(None, description="Mes del viaje, YYYY-MM (simulación)")


class Prediction(BaseModel):
    duration_minutes: float
    model_name: str
    model_alias: str
    model_version: str


@app.get("/health")
def health():
    return {"status": "ok" if "model" in state else "sin modelo",
            "model": f"{MODEL_NAME}@{MODEL_ALIAS}", "model_version": state.get("version"),
            "error": state.get("error")}


@app.post("/predict", response_model=Prediction)
def predict(ride: Ride):
    if "model" not in state:
        try:
            load_model()
        except Exception as exc:
            raise HTTPException(status_code=503, detail=f"Modelo no disponible: {exc}")
    features = {"PULocationID": str(ride.PULocationID), "DOLocationID": str(ride.DOLocationID)}
    duration = float(state["model"].predict([features])[0])
    log_prediction((ride.month, ride.ride_id, ride.PULocationID, ride.DOLocationID,
                    duration, str(state["version"])))
    return Prediction(duration_minutes=round(duration, 2), model_name=MODEL_NAME,
                      model_alias=MODEL_ALIAS, model_version=str(state["version"]))


@app.post("/reload")
def reload():
    try:
        load_model()
    except Exception as exc:
        raise HTTPException(status_code=503, detail=f"No se pudo recargar: {exc}")
    return {"model": f"{MODEL_NAME}@{MODEL_ALIAS}", "model_version": state["version"]}
