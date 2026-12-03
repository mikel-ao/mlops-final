-- Se ejecuta SOLO la primera vez que arranca PostgreSQL (volumen vacío).
-- Una base de datos por servicio, cada una con su usuario.
CREATE USER airflow WITH PASSWORD 'airflow';
CREATE DATABASE airflow OWNER airflow;

CREATE USER mlflow WITH PASSWORD 'mlflow';
CREATE DATABASE mlflow OWNER mlflow;

CREATE USER monitoring WITH PASSWORD 'monitoring';
CREATE DATABASE monitoring OWNER monitoring;

-- Grafana solo lee: usuario de solo lectura sobre la base monitoring.
CREATE USER grafana WITH PASSWORD 'grafana';
GRANT CONNECT ON DATABASE monitoring TO grafana;

\connect monitoring
SET ROLE monitoring;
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
RESET ROLE;

GRANT USAGE ON SCHEMA public TO grafana;
GRANT SELECT ON ALL TABLES IN SCHEMA public TO grafana;
ALTER DEFAULT PRIVILEGES FOR ROLE monitoring IN SCHEMA public GRANT SELECT ON TABLES TO grafana;
