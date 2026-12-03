"""Simulación de tráfico: los viajes del mes llegan a la API como si fueran pasajeros reales."""
import pandas as pd
import requests

from mlops import config as C
from mlops import db
from mlops.data import clean, incoming_path, month_key


def send(year: int, month: int) -> dict:
    key = month_key(year, month)
    try:
        health = requests.get(f"{C.API_URL}/health", timeout=10).json()
    except Exception as exc:
        return {"sent": 0, "reason": f"API no disponible: {exc}"}
    if health.get("status") != "ok":
        return {"sent": 0, "reason": "la API aún no tiene modelo (@best)"}

    df = clean(pd.read_parquet(incoming_path(year, month)), year, month)
    df = df.sample(n=min(C.TRAFFIC_SAMPLE, len(df)), random_state=C.SEED).reset_index(drop=True)
    df["ride_id"] = [f"{key}-{i}" for i in range(len(df))]

    db.delete_month(key)                                  # repetir un mes no duplica datos
    # La duración real se conocería al terminar cada viaje; aquí se guarda ya para poder medir.
    db.insert_ground_truth(list(df[["ride_id"]].assign(month=key, duration=df["duration"])
                                .itertuples(index=False, name=None)))
    errors = 0
    with requests.Session() as s:
        for r in df.itertuples():
            resp = s.post(f"{C.API_URL}/predict", timeout=10, json={
                "PULocationID": int(r.PULocationID), "DOLocationID": int(r.DOLocationID),
                "ride_id": r.ride_id, "month": key})
            errors += resp.status_code != 200
    return {"sent": len(df), "errors": errors, "model_version": health.get("model_version")}
