import numpy as np
import pandas as pd
import pytest

from mlops.monitor import decide, drift_report, prepare_drift_data


def _frame(pu, do, pred):
    return pd.DataFrame({"PULocationID": pu, "DOLocationID": do, "prediction": pred})


@pytest.fixture
def ref():
    rng = np.random.default_rng(0)
    n = 5000
    return _frame(rng.integers(1, 30, n), rng.integers(1, 30, n), rng.normal(15, 3, n))


def test_rare_zones_grouped_and_predictions_clipped(ref):
    cur = _frame([999, 1], [1, 1], [-5.0, 200.0])
    r, c = prepare_drift_data(ref, cur, top_k=50)
    assert c["PULocationID"].tolist() == ["otras", "1"]
    assert c["prediction"].tolist() == [0.0, 60.0]
    assert r["PULocationID"].dtype == object


def test_no_drift_on_same_distribution(ref):
    rng = np.random.default_rng(1)
    n = 5000
    cur = _frame(rng.integers(1, 30, n), rng.integers(1, 30, n), rng.normal(15, 3, n))
    drift, _ = drift_report(ref, cur)
    assert set(drift) == {"drift_pu", "drift_do", "drift_pred"}
    assert all(v < 0.10 for v in drift.values())


def test_drift_detected_when_zones_and_predictions_move(ref):
    rng = np.random.default_rng(2)
    n = 5000
    cur = _frame(np.full(n, 132), rng.integers(1, 30, n), rng.normal(35, 3, n))
    drift, snapshot = drift_report(ref, cur)
    assert drift["drift_pu"] > 0.5            # todo en una zona nueva
    assert drift["drift_do"] < 0.10           # el destino no cambia
    assert drift["drift_pred"] > 0.5
    assert snapshot is not None


@pytest.mark.parametrize("args,expected", [
    ((False, True, 100, 2.0, 3), "quality_alert"),       # la calidad manda: no reentrenar
    ((True, False, 0, None, None), "bootstrap"),
    ((True, True, 0, None, None), "no_traffic"),
    ((True, True, 100, 1.30, 0), "retrain_performance"),
    ((True, True, 100, 1.00, 1), "retrain_drift"),
    ((True, True, 100, 1.05, 0), "ok"),
])
def test_decide(args, expected):
    assert decide(*args) == expected
