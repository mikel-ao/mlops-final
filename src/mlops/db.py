"""Acceso a la base de datos de monitorización (PostgreSQL)."""
import psycopg2
import psycopg2.extras

from mlops import config as C

DDL = """
CREATE TABLE IF NOT EXISTS predictions (
    id BIGSERIAL PRIMARY KEY, ts TIMESTAMPTZ DEFAULT now(), month TEXT, ride_id TEXT,
    pu_location_id INT, do_location_id INT, prediction DOUBLE PRECISION, model_version TEXT);
CREATE TABLE IF NOT EXISTS ground_truth (
    ride_id TEXT PRIMARY KEY, month TEXT, duration DOUBLE PRECISION);
CREATE TABLE IF NOT EXISTS monthly_metrics (
    month TEXT PRIMARY KEY, month_start DATE, n_rows INT,
    pct_null DOUBLE PRECISION, pct_bad_zone DOUBLE PRECISION,
    pct_out_of_month DOUBLE PRECISION, pct_bad_duration DOUBLE PRECISION,
    quality_ok BOOLEAN, quality_problems TEXT,
    drift_pu DOUBLE PRECISION, drift_do DOUBLE PRECISION, drift_pred DOUBLE PRECISION,
    n_drifted INT, rmse DOUBLE PRECISION, rmse_ref DOUBLE PRECISION,
    rmse_ratio DOUBLE PRECISION, n_predictions INT, model_version TEXT,
    decision TEXT, created_at TIMESTAMPTZ DEFAULT now());
CREATE TABLE IF NOT EXISTS model_events (
    id BIGSERIAL PRIMARY KEY, ts TIMESTAMPTZ DEFAULT now(), month TEXT, month_start DATE,
    event TEXT, version TEXT, champion_version TEXT,
    rmse_candidate DOUBLE PRECISION, rmse_champion DOUBLE PRECISION, detail TEXT);
CREATE INDEX IF NOT EXISTS predictions_month ON predictions (month);
"""


def connect(uri: str | None = None):
    return psycopg2.connect(uri or C.MONITORING_DB_URI)


def ensure_tables(uri: str | None = None):
    with connect(uri) as conn, conn.cursor() as cur:
        cur.execute(DDL)


def insert_ground_truth(rows, uri: str | None = None):
    """rows: [(ride_id, month, duration)]. Si el mes se repite, se sobrescribe."""
    with connect(uri) as conn, conn.cursor() as cur:
        psycopg2.extras.execute_values(cur, """
            INSERT INTO ground_truth (ride_id, month, duration) VALUES %s
            ON CONFLICT (ride_id) DO UPDATE SET duration = EXCLUDED.duration""", rows)


def delete_month(month: str, uri: str | None = None):
    """Idempotencia: repetir la ingesta de un mes no duplica sus predicciones."""
    with connect(uri) as conn, conn.cursor() as cur:
        cur.execute("DELETE FROM predictions WHERE month = %s", (month,))
        cur.execute("DELETE FROM ground_truth WHERE month = %s", (month,))


def month_predictions(month: str, uri: str | None = None):
    import pandas as pd
    with connect(uri) as conn:
        return pd.read_sql(
            """SELECT p.pu_location_id, p.do_location_id, p.prediction, p.model_version,
                      g.duration
               FROM predictions p JOIN ground_truth g USING (ride_id)
               WHERE p.month = %s""", conn, params=(month,))


def upsert_metrics(m: dict, uri: str | None = None):
    cols = list(m)
    sets = ", ".join(f"{c} = EXCLUDED.{c}" for c in cols if c != "month")
    with connect(uri) as conn, conn.cursor() as cur:
        cur.execute(
            f"INSERT INTO monthly_metrics ({', '.join(cols)}) VALUES ({', '.join(['%s'] * len(cols))}) "
            f"ON CONFLICT (month) DO UPDATE SET {sets}", [m[c] for c in cols])


def insert_event(e: dict, uri: str | None = None):
    cols = list(e)
    with connect(uri) as conn, conn.cursor() as cur:
        cur.execute(f"INSERT INTO model_events ({', '.join(cols)}) "
                    f"VALUES ({', '.join(['%s'] * len(cols))})", [e[c] for c in cols])
