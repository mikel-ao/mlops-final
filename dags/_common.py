"""Utilidades compartidas por los DAGs (Airflow no lo carga como DAG: no define ninguno)."""
import os
import sys

PROJECT_SRC = os.path.join(os.environ.get("PROJECT_DIR", "/opt/airflow/project"), "src")


def mlops():
    """Importa el paquete mlops DENTRO de la tarea, no al leer el DAG."""
    if PROJECT_SRC not in sys.path:
        sys.path.insert(0, PROJECT_SRC)
    import mlops.data  # noqa: F401
    return sys.modules["mlops"]


def period(context) -> dict:
    """Año y mes: de los parámetros (lanzado a mano o por otro DAG) o del intervalo programado."""
    p = context["params"]
    if p.get("year") and p.get("month"):
        return {"year": int(p["year"]), "month": int(p["month"])}
    start = context.get("data_interval_start")
    if start is None:
        raise ValueError("Lanzado a mano sin parámetros: indica year y month")
    return {"year": start.year, "month": start.month}
