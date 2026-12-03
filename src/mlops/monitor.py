"""Monitorización mensual: calidad del dato, data drift y rendimiento del modelo.

El drift lo calcula Evidently (métrica ValueDrift, distancia de Jensen-Shannon). Cada mes
se guarda un run en el experimento de monitorización de MLflow con las métricas y el
informe HTML de Evidently como artefacto (en MinIO).
"""
import os
import tempfile

import pandas as pd

from mlops import config as C
from mlops import db, registry
from mlops.data import incoming_path, month_key, quality_report
from mlops.model import rmse, to_dicts

os.environ.setdefault("EVIDENTLY_DISABLE_TELEMETRY", "1")

# Columna de la tabla monthly_metrics -> columna que vigila Evidently
DRIFT_COLUMNS = {"drift_pu": "PULocationID", "drift_do": "DOLocationID",
                 "drift_pred": "prediction"}
ZONE_COLUMNS = ["PULocationID", "DOLocationID"]


def prepare_drift_data(ref: pd.DataFrame, cur: pd.DataFrame, top_k: int = 50):
    """Deja referencia y mes actual listos para Evidently.

    Zonas: las que no están entre las top_k más frecuentes de la referencia se agrupan en
    "otras". Con 265 zonas y unos miles de viajes, las zonas raras solo añaden ruido de
    muestreo. Predicciones: recortadas a 0-60 min, el mismo rango que el entrenamiento.
    """
    ref, cur = ref[list(DRIFT_COLUMNS.values())].copy(), cur[list(DRIFT_COLUMNS.values())].copy()
    for col in ZONE_COLUMNS:
        r, c = ref[col].astype(str), cur[col].astype(str)
        top = set(r.value_counts().index[:top_k])
        ref[col], cur[col] = r.where(r.isin(top), "otras"), c.where(c.isin(top), "otras")
    for df in (ref, cur):
        df["prediction"] = df["prediction"].astype(float).clip(0, 60)
    return ref, cur


def drift_report(ref: pd.DataFrame, cur: pd.DataFrame):
    """Informe de drift de Evidently: distancia de Jensen-Shannon por columna.

    Devuelve ({"drift_pu": ..., "drift_do": ..., "drift_pred": ...}, snapshot de Evidently).
    Ojo: Evidently usa logaritmo natural, así que la distancia va de 0 a ~0,83 (no de 0 a 1).
    """
    from evidently import DataDefinition, Dataset, Report
    from evidently.metrics import ValueDrift

    ref, cur = prepare_drift_data(ref, cur)
    definition = DataDefinition(categorical_columns=ZONE_COLUMNS, numerical_columns=["prediction"])
    report = Report([ValueDrift(column=col, method="jensenshannon",
                                threshold=C.DRIFT_THRESHOLD, nbinsx=30)
                     for col in DRIFT_COLUMNS.values()])
    snapshot = report.run(Dataset.from_pandas(cur, data_definition=definition),
                          Dataset.from_pandas(ref, data_definition=definition))
    by_column = {m["config"]["column"]: float(m["value"]) for m in snapshot.dict()["metrics"]}
    return {key: by_column[col] for key, col in DRIFT_COLUMNS.items()}, snapshot


def log_to_mlflow(m: dict, snapshot=None) -> None:
    """Un run por mes en el experimento de monitorización, con el informe HTML de Evidently.

    Es un registro para consultar después: si falla, la monitorización sigue adelante.
    """
    try:
        import mlflow
        mlflow.set_tracking_uri(C.MLFLOW_TRACKING_URI)
        mlflow.set_experiment(C.MONITORING_EXPERIMENT)
        with mlflow.start_run(run_name=m["month"]):
            mlflow.set_tags({"month": m["month"], "decision": m["decision"],
                             "model_version": str(m["model_version"]),
                             "quality_ok": str(m["quality_ok"])})
            mlflow.log_metrics({k: float(v) for k, v in m.items()
                                if isinstance(v, (int, float)) and not isinstance(v, bool)})
            if snapshot is not None:
                with tempfile.TemporaryDirectory() as tmp:
                    path = os.path.join(tmp, f"evidently_drift_{m['month']}.html")
                    snapshot.save_html(path)
                    mlflow.log_artifact(path, artifact_path="evidently")
    except Exception as exc:
        print(f"No se pudo registrar la monitorización en MLflow: {exc}")


def decide(quality_ok: bool, has_model: bool, n_pred: int, rmse_ratio, n_drifted) -> str:
    """Reglas de decisión. La calidad es una puerta: con datos rotos NO se reentrena."""
    if not quality_ok:
        return "quality_alert"
    if not has_model:
        return "bootstrap"
    if n_pred == 0:
        return "no_traffic"
    if rmse_ratio is not None and rmse_ratio > C.RMSE_MAX_RATIO:
        return "retrain_performance"
    if n_drifted is not None and n_drifted >= C.DRIFT_MIN_FEATURES:
        return "retrain_drift"
    return "ok"


def run(year: int, month: int) -> dict:
    key = month_key(year, month)
    q = quality_report(pd.read_parquet(incoming_path(year, month)), year, month)
    m = {"month": key, "month_start": f"{key}-01", **q,
         "drift_pu": None, "drift_do": None, "drift_pred": None, "n_drifted": None,
         "rmse": None, "rmse_ref": None, "rmse_ratio": None, "n_predictions": 0,
         "model_version": None}

    snapshot = None
    champ = registry.champion()
    if champ is not None and q["quality_ok"]:
        preds = db.month_predictions(key)
        m["n_predictions"] = len(preds)
        m["model_version"] = champ.version
        if len(preds):
            ref = pd.read_parquet(champ.tags["train_data"])        # referencia grande: menos ruido
            ref = ref.sample(n=min(len(ref), 20000), random_state=C.SEED)
            ref_pred = registry.load_version(champ.version).predict(to_dicts(ref))
            ref["prediction"] = ref_pred
            cur = preds.rename(columns={"pu_location_id": "PULocationID",
                                        "do_location_id": "DOLocationID"})
            drift, snapshot = drift_report(ref, cur)
            m.update(drift)
            m["n_drifted"] = sum(d > C.DRIFT_THRESHOLD
                                 for d in (m["drift_pu"], m["drift_do"], m["drift_pred"]))
            m["rmse"] = rmse(preds["duration"], preds["prediction"])
            m["rmse_ref"] = float(champ.tags["rmse_val"])
            m["rmse_ratio"] = m["rmse"] / m["rmse_ref"]

    m["decision"] = decide(q["quality_ok"], champ is not None, m["n_predictions"],
                           m["rmse_ratio"], m["n_drifted"])
    db.upsert_metrics(m)
    log_to_mlflow(m, snapshot)
    print({k: (round(v, 4) if isinstance(v, float) else v) for k, v in m.items()})
    return m
