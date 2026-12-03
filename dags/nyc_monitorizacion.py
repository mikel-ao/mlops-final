"""DAG 2 · Monitorización: calidad del dato, data drift y rendimiento del mes. Decide si hay
que reentrenar y, si hace falta, lanza el entrenamiento y espera a que termine."""
from datetime import datetime

from airflow.providers.standard.operators.empty import EmptyOperator
from airflow.providers.standard.operators.trigger_dagrun import TriggerDagRunOperator
from airflow.sdk import Param, dag, task

from _common import mlops, period

RETRAIN = {"bootstrap", "retrain_performance", "retrain_drift"}


@dag(
    dag_id="nyc_monitorizacion",
    schedule=None,                      # la lanza la ingesta
    start_date=datetime(2023, 1, 1),
    catchup=False,
    is_paused_upon_creation=False,      # si estuviera pausado, la cadena se quedaría parada
    render_template_as_native_obj=True,
    params={"year": Param(None, type=["null", "integer"]),
            "month": Param(None, type=["null", "integer"], minimum=1, maximum=12)},
    tags=["final", "monitorizacion"],
)
def nyc_monitorizacion():

    @task
    def periodo(**context) -> dict:
        return period(context)

    @task
    def calcular_metricas(p: dict) -> dict:
        mlops()
        from mlops.monitor import run
        m = run(p["year"], p["month"])
        return {"decision": m["decision"], "quality_ok": m["quality_ok"]}

    @task.branch
    def decidir(m: dict) -> str:
        print(f"Decisión: {m['decision']}")
        return "lanzar_entrenamiento" if m["decision"] in RETRAIN else "sin_reentrenar"

    p = periodo()
    rama = decidir(calcular_metricas(p))

    entrenar = TriggerDagRunOperator(
        task_id="lanzar_entrenamiento",
        trigger_dag_id="nyc_entrenamiento",
        conf="{{ ti.xcom_pull(task_ids='periodo') }}",
        wait_for_completion=True,
        poke_interval=10,
        allowed_states=["success"],
        failed_states=["failed"],
    )
    rama >> [entrenar, EmptyOperator(task_id="sin_reentrenar")]


nyc_monitorizacion()
