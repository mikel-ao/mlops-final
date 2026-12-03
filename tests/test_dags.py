from pathlib import Path

import pytest

DAGS = Path(__file__).resolve().parents[1] / "dags"
EXPECTED = {"nyc_ingesta", "nyc_monitorizacion", "nyc_entrenamiento", "nyc_despliegue"}


@pytest.fixture(scope="module")
def dagbag():
    pytest.importorskip("airflow")
    import sys
    sys.path.insert(0, str(DAGS))          # Airflow añade la carpeta de DAGs al path; aquí, a mano
    from airflow.models import DagBag
    return DagBag(dag_folder=str(DAGS))


def test_no_import_errors(dagbag):
    assert dagbag.import_errors == {}


def test_all_dags_present(dagbag):
    assert EXPECTED <= set(dagbag.dag_ids)


def test_ingesta_replays_2023_one_month_at_a_time(dagbag):
    dag = dagbag.get_dag("nyc_ingesta")
    assert dag.catchup and dag.max_active_runs == 1


def test_downstream_dags_start_unpaused(dagbag):
    for dag_id in EXPECTED - {"nyc_ingesta"}:
        assert dagbag.get_dag(dag_id).is_paused_upon_creation is False
