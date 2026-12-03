"""Datos: descarga, drift simulado, calidad, limpieza y partición train / val."""
import urllib.request

import numpy as np
import pandas as pd

from mlops import config as C


def month_key(year: int, month: int) -> str:
    return f"{year}-{month:02d}"


def raw_path(year: int, month: int):
    return C.RAW_DIR / f"yellow_tripdata_{month_key(year, month)}.parquet"


def incoming_path(year: int, month: int):
    return C.INCOMING_DIR / f"yellow_{month_key(year, month)}.parquet"


def ensure_raw(year: int, month: int):
    """El dataset ya está en la VM; si falta un mes, se descarga (a .tmp y luego se renombra)."""
    path = raw_path(year, month)
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".tmp")
        urllib.request.urlretrieve(f"{C.TLC_URL}/{path.name}", tmp)
        tmp.rename(path)
    return path


def simulate_drift(df: pd.DataFrame, year: int, month: int) -> pd.DataFrame:
    """Aplica al mes el escenario de config.py, como si el mundo hubiera cambiado."""
    df = df.copy()
    rng = np.random.default_rng(C.SEED + year * 100 + month)

    if (year, month) >= C.CONCEPT_DRIFT_FROM:                       # concept drift
        mask = df["PULocationID"].isin(C.MANHATTAN_CORE)
        dur = df.loc[mask, "tpep_dropoff_datetime"] - df.loc[mask, "tpep_pickup_datetime"]
        df.loc[mask, "tpep_dropoff_datetime"] = (
            df.loc[mask, "tpep_pickup_datetime"] + dur * C.CONCEPT_DRIFT_FACTOR)

    if (year, month) == C.DATA_DRIFT_MONTH:                          # data drift
        n_air = int(len(df) * C.DATA_DRIFT_SHARE)
        idx = rng.choice(df.index, size=n_air, replace=False)
        df.loc[idx, "PULocationID"] = rng.choice(C.DATA_DRIFT_ZONES, size=n_air).astype(
            df["PULocationID"].dtype)

    if (year, month) == C.QUALITY_INCIDENT_MONTH:                    # incidente de calidad
        df["PULocationID"] = df["PULocationID"].astype("float")
        n_bad = int(len(df) * C.QUALITY_INCIDENT_NULL_SHARE)
        idx = rng.choice(df.index, size=n_bad, replace=False)
        df.loc[idx, "PULocationID"] = np.nan
    return df


def quality_report(df: pd.DataFrame, year: int, month: int) -> dict:
    """Calidad del dato ANTES de limpiar: si falla, no se reentrena con esto."""
    n = len(df)
    key = ["tpep_pickup_datetime", "tpep_dropoff_datetime"] + C.CATEGORICAL
    pct_null = float(df[key].isna().any(axis=1).mean() * 100) if n else 100.0
    zones = df[C.CATEGORICAL]
    bad_zone = ~zones.apply(lambda s: s.between(1, 265)).all(axis=1) & zones.notna().all(axis=1)
    pct_bad_zone = float(bad_zone.mean() * 100) if n else 100.0
    pickup = df["tpep_pickup_datetime"]
    out = (pickup.dt.year != year) | (pickup.dt.month != month)
    pct_out_of_month = float(out.mean() * 100) if n else 100.0
    dur = (df["tpep_dropoff_datetime"] - pickup).dt.total_seconds() / 60
    pct_bad_duration = float((~dur.between(1, 60)).mean() * 100) if n else 100.0

    problems = []
    if n < C.QUALITY_MIN_ROWS:
        problems.append(f"solo {n} filas")
    if pct_null > C.QUALITY_MAX_PCT_NULL:
        problems.append(f"{pct_null:.1f}% de nulos")
    if pct_bad_zone > C.QUALITY_MAX_PCT_BAD_ZONE:
        problems.append(f"{pct_bad_zone:.1f}% de zonas fuera de rango")
    if pct_out_of_month > C.QUALITY_MAX_PCT_OUT_OF_MONTH:
        problems.append(f"{pct_out_of_month:.1f}% de viajes de otro mes")
    return {
        "n_rows": n, "pct_null": round(pct_null, 3), "pct_bad_zone": round(pct_bad_zone, 3),
        "pct_out_of_month": round(pct_out_of_month, 3),
        "pct_bad_duration": round(pct_bad_duration, 3),
        "quality_ok": not problems, "quality_problems": "; ".join(problems),
    }


def clean(df: pd.DataFrame, year: int, month: int) -> pd.DataFrame:
    """Limpieza: solo el mes correcto, zonas válidas, duración 1-60 min, ids como texto."""
    df = df.dropna(subset=C.CATEGORICAL + ["tpep_pickup_datetime", "tpep_dropoff_datetime"])
    pickup = df["tpep_pickup_datetime"]
    df = df[(pickup.dt.year == year) & (pickup.dt.month == month)].copy()
    df["duration"] = (df.tpep_dropoff_datetime - df.tpep_pickup_datetime).dt.total_seconds() / 60
    df = df[df.duration.between(1, 60)]
    for col in C.CATEGORICAL:
        df = df[df[col].between(1, 265)]
        df[col] = df[col].astype(int).astype(str)
    return df[["tpep_pickup_datetime"] + C.CATEGORICAL + ["duration"]].reset_index(drop=True)


def split_train_val(df: pd.DataFrame):
    """Partición temporal dentro del mes: los últimos 7 días validan (son los más recientes)."""
    cut = df["tpep_pickup_datetime"].max().normalize() - pd.Timedelta(days=6)
    return df[df.tpep_pickup_datetime < cut], df[df.tpep_pickup_datetime >= cut]
