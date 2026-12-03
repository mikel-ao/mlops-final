"""Ingesta: el mes llega (con el drift simulado del escenario) y se deja en data/incoming."""
import pandas as pd

from mlops.data import ensure_raw, incoming_path, quality_report, simulate_drift


def receive_month(year: int, month: int) -> dict:
    df = pd.read_parquet(ensure_raw(year, month))
    df = simulate_drift(df, year, month)
    out = incoming_path(year, month)
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(out)
    q = quality_report(df, year, month)
    print(f"{out.name}: {len(df):,} filas | calidad {'OK' if q['quality_ok'] else 'FALLA: ' + q['quality_problems']}")
    return {"path": str(out), **q}
