"""MLflow: registrar candidatos, duelo champion / challenger, alias @best y aviso a la API."""
import pandas as pd

from mlops import config as C
from mlops.model import rmse, to_dicts


def _client():
    import mlflow
    from mlflow import MlflowClient
    mlflow.set_tracking_uri(C.MLFLOW_TRACKING_URI)
    return MlflowClient()


def register_candidate(pipe, rmse_val: float, month: str, train_path: str, val_path: str,
                       n_train: int) -> str:
    """Guarda el modelo en MLflow y lo registra como CANDIDATO (sin tocar @best)."""
    import mlflow
    import mlflow.sklearn
    client = _client()
    mlflow.set_experiment(C.EXPERIMENT)
    with mlflow.start_run(run_name=f"train-{month}") as run:
        mlflow.log_params({"month": month, "train_data": train_path, "valid_data": val_path,
                           "n_train": n_train,
                           "model": "Pipeline(DictVectorizer, LinearRegression)"})
        mlflow.log_metric("rmse_val", rmse_val)
        mlflow.sklearn.log_model(
            pipe, name="model",
            serialization_format=mlflow.sklearn.SERIALIZATION_FORMAT_CLOUDPICKLE,
            registered_model_name=C.MODEL_NAME)
        run_id = run.info.run_id
    version = max(client.search_model_versions(f"name='{C.MODEL_NAME}' and run_id='{run_id}'"),
                  key=lambda v: int(v.version)).version
    for k, v in {"status": "candidate", "month": month, "train_data": train_path,
                 "valid_data": val_path, "rmse_val": f"{rmse_val:.4f}"}.items():
        client.set_model_version_tag(C.MODEL_NAME, version, k, v)
    return version


def champion():
    """La versión que tiene @best ahora (o None si todavía no hay)."""
    from mlflow.exceptions import MlflowException
    try:
        return _client().get_model_version_by_alias(C.MODEL_NAME, C.ALIAS)
    except MlflowException:
        return None


def load_version(version: str):
    import mlflow.sklearn
    _client()
    return mlflow.sklearn.load_model(f"models:/{C.MODEL_NAME}/{version}")


def latest_candidate():
    vs = _client().search_model_versions(f"name='{C.MODEL_NAME}' and tag.status='candidate'")
    return max(vs, key=lambda v: int(v.version)) if vs else None


def duel(version: str | None = None) -> dict:
    """Champion vs challenger sobre los MISMOS datos: la validación del candidato."""
    client = _client()
    cand = client.get_model_version(C.MODEL_NAME, version) if version else latest_candidate()
    if cand is None:
        return {"promoted": False, "detail": "no hay candidatos"}
    val = pd.read_parquet(cand.tags["valid_data"])
    y = val["duration"].values
    rmse_cand = rmse(y, load_version(cand.version).predict(to_dicts(val)))

    champ = champion()
    if champ is None:
        rmse_champ = None
        promoted = True
    else:
        rmse_champ = rmse(y, load_version(champ.version).predict(to_dicts(val)))
        # mejora mínima: no cambiar de modelo por diferencias que son ruido
        promoted = rmse_cand < rmse_champ * (1 - C.PROMOTION_MIN_IMPROVEMENT)

    if promoted:
        client.set_registered_model_alias(C.MODEL_NAME, C.ALIAS, cand.version)
        client.set_model_version_tag(C.MODEL_NAME, cand.version, "status", "champion")
        if champ is not None:
            client.set_model_version_tag(C.MODEL_NAME, champ.version, "status", "retired")
    else:
        client.set_model_version_tag(C.MODEL_NAME, cand.version, "status", "rejected")
    detail = (f"@{C.ALIAS} -> v{cand.version}" if promoted else
              f"@{C.ALIAS} se queda en v{champ.version}")
    print(f"challenger v{cand.version}: RMSE {rmse_cand:.4f} | champion "
          f"{'—' if champ is None else f'v{champ.version}: RMSE {rmse_champ:.4f}'} | {detail}")
    return {"promoted": promoted, "version": cand.version, "month": cand.tags.get("month"),
            "champion_version": None if champ is None else champ.version,
            "rmse_candidate": rmse_cand, "rmse_champion": rmse_champ, "detail": detail}


def reload_api() -> dict:
    import requests
    try:
        r = requests.post(f"{C.API_URL}/reload", timeout=60)
        return {"status_code": r.status_code, "body": r.json()}
    except Exception as exc:          # la API caída no debe romper el despliegue del modelo
        return {"status_code": None, "body": str(exc)}
