"""DAG 4 · Despliegue: duelo champion / challenger, alias @best y recarga de la API."""
from datetime import datetime

from airflow.sdk import Param, dag, task

from _common import mlops


@dag(
    dag_id="nyc_despliegue",
    schedule=None,
    start_date=datetime(2023, 1, 1),
    catchup=False,
    is_paused_upon_creation=False,
    params={"version": Param(None, type=["null", "string"],
                             description="Versión candidata; vacío = la última candidata")},
    tags=["final", "despliegue"],
)
def nyc_despliegue():

    @task
    def duelo(**context) -> dict:
        mlops()
        from mlops.registry import duel
        v = context["params"].get("version")
        return duel(str(v) if v else None)

    @task
    def recargar_api(result: dict) -> dict:
        mlops()
        from mlops.registry import reload_api
        r = reload_api() if result["promoted"] else {"status_code": None, "body": "sin cambios"}
        print(r)
        return r

    @task
    def registrar_evento(result: dict, recarga: dict):
        mlops()
        from mlops import db
        month = result.get("month")
        db.insert_event({
            "month": month, "month_start": f"{month}-01" if month else None,
            "event": "promoted" if result["promoted"] else "rejected",
            "version": result.get("version"), "champion_version": result.get("champion_version"),
            "rmse_candidate": result.get("rmse_candidate"),
            "rmse_champion": result.get("rmse_champion"),
            "detail": f"{result.get('detail')} | reload: {recarga.get('status_code')}",
        })

    r = duelo()
    registrar_evento(r, recargar_api(r))


nyc_despliegue()
