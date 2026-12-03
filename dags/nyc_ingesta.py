"""DAG 1 · Ingesta: cada mes de 2023 llega, se simula el tráfico hacia la API y se lanza la
monitorización. Es el único DAG con horario: al activarlo, recorre 2023 mes a mes (catchup)
y, como espera a que termine toda la cadena, nunca se solapan dos meses."""
from datetime import datetime

from airflow.providers.standard.operators.trigger_dagrun import TriggerDagRunOperator
from airflow.sdk import Param, dag, task

from _common import mlops, period


@dag(
    dag_id="nyc_ingesta",
    schedule="@monthly",
    start_date=datetime(2023, 1, 1),
    end_date=datetime(2023, 12, 31),
    catchup=True,                       # recorre todos los meses pendientes de 2023
    max_active_runs=1,                  # de uno en uno
    render_template_as_native_obj=True, # el conf de abajo llega como dict, no como texto
    params={"year": Param(None, type=["null", "integer"]),
            "month": Param(None, type=["null", "integer"], minimum=1, maximum=12)},
    tags=["final", "ingesta"],
)
def nyc_ingesta():

    @task
    def periodo(**context) -> dict:
        return period(context)

    @task
    def recibir_mes(p: dict) -> dict:
        mlops()
        from mlops.ingest import receive_month
        return receive_month(p["year"], p["month"])

    @task
    def simular_trafico(p: dict, _recibido: dict) -> dict:
        mlops()
        from mlops.traffic import send
        result = send(p["year"], p["month"])
        print(result)
        return result

    p = periodo()
    recibido = recibir_mes(p)
    trafico = simular_trafico(p, recibido)

    monitorizar = TriggerDagRunOperator(
        task_id="lanzar_monitorizacion",
        trigger_dag_id="nyc_monitorizacion",
        conf="{{ ti.xcom_pull(task_ids='periodo') }}",
        wait_for_completion=True,       # el mes no termina hasta que termina toda la cadena
        poke_interval=10,
        allowed_states=["success"],
        failed_states=["failed"],
    )
    trafico >> monitorizar


nyc_ingesta()
