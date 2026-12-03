"""Monitorización mensual: calidad del dato, data drift y rendimiento del modelo."""
import numpy as np
import pandas as pd
from scipy.spatial.distance import jensenshannon

from mlops import config as C
from mlops import db, registry
from mlops.data import incoming_path, month_key, quality_report
from mlops.model import rmse, to_dicts


def js_categorical(ref: pd.Series, cur: pd.Series, top_k: int = 50) -> float:
    """Distancia de Jensen-Shannon entre dos distribuciones de categorías (0 = iguales, 1 = disjuntas).

    Las zonas fuera de las top_k más frecuentes de la referencia se agrupan en "otras": con
    265 zonas y unos miles de viajes, las zonas raras solo añadirían ruido de muestreo.
    """
    ref, cur = ref.astype(str), cur.astype(str)
    top = set(ref.value_counts().index[:top_k])
    ref = ref.where(ref.isin(top), "otras").value_counts(normalize=True)
    cur = cur.where(cur.isin(top), "otras").value_counts(normalize=True)
    cats = ref.index.union(cur.index)
    return float(jensenshannon(ref.reindex(cats, fill_value=0), cur.reindex(cats, fill_value=0), base=2))


def js_numeric(ref, cur, bins=np.arange(0, 62, 2)) -> float:
    """Igual, para una variable numérica (las predicciones), agrupada en tramos de 2 minutos."""
    p, _ = np.histogram(np.clip(ref, 0, 60), bins=bins)
    q, _ = np.histogram(np.clip(cur, 0, 60), bins=bins)
    return float(jensenshannon(p / p.sum(), q / q.sum(), base=2))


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

    champ = registry.champion()
    if champ is not None and q["quality_ok"]:
        preds = db.month_predictions(key)
        m["n_predictions"] = len(preds)
        m["model_version"] = champ.version
        if len(preds):
            ref = pd.read_parquet(champ.tags["train_data"])        # referencia grande: menos ruido
            ref = ref.sample(n=min(len(ref), 20000), random_state=C.SEED)
            ref_pred = registry.load_version(champ.version).predict(to_dicts(ref))
            m["drift_pu"] = js_categorical(ref["PULocationID"], preds["pu_location_id"])
            m["drift_do"] = js_categorical(ref["DOLocationID"], preds["do_location_id"])
            m["drift_pred"] = js_numeric(ref_pred, preds["prediction"].values)
            m["n_drifted"] = sum(d > C.DRIFT_THRESHOLD
                                 for d in (m["drift_pu"], m["drift_do"], m["drift_pred"]))
            m["rmse"] = rmse(preds["duration"], preds["prediction"])
            m["rmse_ref"] = float(champ.tags["rmse_val"])
            m["rmse_ratio"] = m["rmse"] / m["rmse_ref"]

    m["decision"] = decide(q["quality_ok"], champ is not None, m["n_predictions"],
                           m["rmse_ratio"], m["n_drifted"])
    db.upsert_metrics(m)
    print({k: (round(v, 4) if isinstance(v, float) else v) for k, v in m.items()})
    return m
