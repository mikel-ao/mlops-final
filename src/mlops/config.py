"""Configuración común: rutas, servicios, umbrales y escenario de drift simulado.

Todo lo que cambia entre el Mac, la VM y Docker se lee de variables de entorno.
"""
import os
from pathlib import Path

PROJECT_DIR = Path(os.environ.get("PROJECT_DIR", Path(__file__).resolve().parents[2]))
DATA_DIR = PROJECT_DIR / "data"
RAW_DIR = DATA_DIR / "raw"              # parquet tal cual (el dataset de la VM)
INCOMING_DIR = DATA_DIR / "incoming"    # el mes "como llega" (con el drift simulado)
PROCESSED_DIR = DATA_DIR / "processed"  # limpio y partido en train / val

TLC_URL = "https://d37ci6vzurychx.cloudfront.net/trip-data"

MLFLOW_TRACKING_URI = os.environ.get("MLFLOW_TRACKING_URI", "http://127.0.0.1:5000")
MONITORING_DB_URI = os.environ.get(
    "MONITORING_DB_URI", "postgresql://monitoring:monitoring@127.0.0.1:5432/monitoring")
API_URL = os.environ.get("API_URL", "http://127.0.0.1:9696")

EXPERIMENT = "nyc-taxi-final"
MONITORING_EXPERIMENT = "nyc-taxi-monitoring"   # un run por mes + informe de Evidently
MODEL_NAME = "nyc-taxi-prediction"
ALIAS = "best"
CATEGORICAL = ["PULocationID", "DOLocationID"]

# --- simulación de tráfico ----------------------------------------------------------------
TRAFFIC_SAMPLE = int(os.environ.get("TRAFFIC_SAMPLE", 5000))   # viajes que se envían a la API
SEED = 42

# --- umbrales de monitorización -------------------------------------------------------------
QUALITY_MAX_PCT_NULL = 5.0          # % de nulos en columnas clave
QUALITY_MAX_PCT_BAD_ZONE = 1.0      # % de zonas fuera de 1..265
QUALITY_MAX_PCT_OUT_OF_MONTH = 5.0  # % de viajes con fecha de otro mes
QUALITY_MIN_ROWS = 1000

# Distancia de Jensen-Shannon (la de Evidently, con logaritmo natural: va de 0 a ~0,83) a partir
# de la cual hay drift. Calibrado con el año simulado: los meses normales dan como mucho
# ~0,07 (ruido de muestreo) y el data drift de octubre ~0,28. 0,15 deja margen a los dos
# lados. El valor por defecto de Evidently (0,10) queda demasiado cerca del ruido.
DRIFT_THRESHOLD = 0.15
DRIFT_MIN_FEATURES = 1              # basta con que derive una de (PU, DO, predicción)
RMSE_MAX_RATIO = 1.10               # RMSE real / RMSE de referencia: +10 % = degradación
PROMOTION_MIN_IMPROVEMENT = 0.01    # el challenger debe mejorar al champion al menos un 1 %

# --- escenario de drift simulado (se aplica en la ingesta) ------------------------------------
# Concept drift: desde julio, los viajes que salen del centro de Manhattan tardan un 50 % más
# (obras). Mismos datos de entrada, otra respuesta: solo lo delata el rendimiento.
CONCEPT_DRIFT_FROM = (2023, 7)
CONCEPT_DRIFT_FACTOR = 1.5
MANHATTAN_CORE = [161, 162, 163, 164, 170, 186, 230, 234, 236, 237, 48, 68, 100, 107, 246]

# Data drift: en octubre, un 30 % de los viajes sale de los aeropuertos (JFK 132, LaGuardia 138).
# Cambian los datos de entrada: lo delata la distribución de zonas.
DATA_DRIFT_MONTH = (2023, 10)
DATA_DRIFT_ZONES = [132, 138]
DATA_DRIFT_SHARE = 0.30

# Incidente de calidad: en noviembre se "rompe" la fuente y un 10 % de las zonas llega vacía.
# Debe dar alerta de calidad y NO reentrenar.
QUALITY_INCIDENT_MONTH = (2023, 11)
QUALITY_INCIDENT_NULL_SHARE = 0.10
