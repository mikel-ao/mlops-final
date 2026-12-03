import numpy as np
import pandas as pd

from mlops import config as C
from mlops.data import clean, quality_report, simulate_drift, split_train_val


def make_month(year=2023, month=3, n=2000, seed=0):
    rng = np.random.default_rng(seed)
    start = pd.Timestamp(f"{year}-{month:02d}-01")
    pickup = start + pd.to_timedelta(rng.integers(0, 28 * 86400, n), unit="s")
    dur = rng.uniform(2, 50, n)
    zones = np.array([161, 162, 50, 51, 52, 132])
    return pd.DataFrame({
        "tpep_pickup_datetime": pickup,
        "tpep_dropoff_datetime": pickup + pd.to_timedelta(dur * 60, unit="s"),
        "PULocationID": rng.choice(zones, n).astype("int32"),
        "DOLocationID": rng.choice(zones, n).astype("int32"),
    })


def test_clean_filters_and_casts():
    df = make_month()
    df.loc[0, "tpep_dropoff_datetime"] = df.loc[0, "tpep_pickup_datetime"]          # 0 min
    df.loc[1, "tpep_pickup_datetime"] = pd.Timestamp("2008-12-31")                  # otro mes
    df.loc[2, "PULocationID"] = 999                                                 # zona inválida
    out = clean(df, 2023, 3)
    assert len(out) == len(df) - 3
    assert out["duration"].between(1, 60).all()
    assert out["PULocationID"].map(type).eq(str).all()


def test_quality_ok_on_normal_month():
    q = quality_report(make_month(), 2023, 3)
    assert q["quality_ok"], q["quality_problems"]


def test_quality_fails_with_nulls():
    df = make_month(*C.QUALITY_INCIDENT_MONTH)
    df = simulate_drift(df, *C.QUALITY_INCIDENT_MONTH)
    q = quality_report(df, *C.QUALITY_INCIDENT_MONTH)
    assert not q["quality_ok"] and "nulos" in q["quality_problems"]


def test_concept_drift_lengthens_manhattan_trips():
    y, m = C.CONCEPT_DRIFT_FROM
    df = make_month(y, m)
    after = simulate_drift(df, y, m)
    core = df["PULocationID"].isin(C.MANHATTAN_CORE)
    before_d = (df.tpep_dropoff_datetime - df.tpep_pickup_datetime)[core]
    after_d = (after.tpep_dropoff_datetime - after.tpep_pickup_datetime)[core]
    assert np.allclose(after_d / before_d, C.CONCEPT_DRIFT_FACTOR)


def test_data_drift_moves_pickups_to_airports():
    y, m = C.DATA_DRIFT_MONTH
    after = simulate_drift(make_month(y, m), y, m)
    assert after["PULocationID"].isin(C.DATA_DRIFT_ZONES).mean() >= C.DATA_DRIFT_SHARE


def test_split_last_week_is_validation():
    tr, va = split_train_val(clean(make_month(), 2023, 3))
    assert tr["tpep_pickup_datetime"].max() < va["tpep_pickup_datetime"].min()
