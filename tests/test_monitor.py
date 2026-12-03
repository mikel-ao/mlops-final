import numpy as np
import pandas as pd
import pytest

from mlops.monitor import decide, js_categorical, js_numeric


def test_js_identical_is_zero():
    s = pd.Series(["1", "2", "3"] * 100)
    assert js_categorical(s, s) == pytest.approx(0, abs=1e-9)


def test_js_disjoint_is_one():
    assert js_categorical(pd.Series(["1"] * 50), pd.Series(["2"] * 50)) == pytest.approx(1)


def test_js_numeric_detects_shift():
    rng = np.random.default_rng(0)
    a = rng.normal(15, 3, 5000)
    assert js_numeric(a, rng.normal(15, 3, 5000)) < 0.1
    assert js_numeric(a, rng.normal(30, 3, 5000)) > 0.5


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
