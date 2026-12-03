"""DAG 3 · Entrenamiento: limpieza -> train -> registro del candidato en MLflow, y lanza
el despliegue. No toca el alias: eso lo decide el despliegue con el duelo."""
from datetime import datetime

from airflow.providers.standard.operators.trigger_dagrun import TriggerDagRunOperator
from airflow.sdk import Param, dag, task

from _common import mlops, period


@dag(
    dag_id="nyc_entrenamiento",
    schedule=None,
    start_date=datetime(2023, 1, 1),
    catchup=False,
    is_paused_upon_creation=False,
    render_template_as_native_obj=True,
    params={"year": Param(None, type=["null", "integer"]),
            "month": Param(None, type=["null", "integer"], minimum=1, maximum=12)},
    tags=["final", "entrenamiento"],
)
def nyc_entrenamiento():

    @task
    def periodo(**context) -> dict:
        return period(context)

    @task
    def limpiar(p: dict) -> dict:
        mlops()
        from mlops.training import clean_month
        return clean_month(p["year"], p["month"])

    @task
    def entrenar_y_registrar(p: dict, paths: dict) -> dict:
        mlops()
        from mlops.training import train_and_register
        return {"version": train_and_register(p["year"], p["month"], paths)}

    p = periodo()
    candidato = entrenar_y_registrar(p, limpiar(p))

    desplegar = TriggerDagRunOperator(
        task_id="lanzar_despliegue",
        trigger_dag_id="nyc_despliegue",
        conf="{{ ti.xcom_pull(task_ids='entrenar_y_registrar') }}",
        wait_for_completion=True,
        poke_interval=10,
        allowed_states=["success"],
        failed_states=["failed"],
    )
    candidato >> desplegar


nyc_entrenamiento()
