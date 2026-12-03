from fastapi.testclient import TestClient

import main


class FakeModel:
    def predict(self, rows):
        assert isinstance(rows[0]["PULocationID"], str)     # la API convierte a texto
        return [12.345 for _ in rows]


def client_with_model():
    main.state.clear()
    main.state.update(model=FakeModel(), version="7")
    return TestClient(main.app)          # sin "with": no se ejecuta el arranque (no hay MLflow)


def test_health():
    r = client_with_model().get("/health")
    assert r.json()["status"] == "ok" and r.json()["model_version"] == "7"


def test_predict():
    r = client_with_model().post("/predict", json={"PULocationID": 43, "DOLocationID": 151})
    assert r.status_code == 200
    assert r.json()["duration_minutes"] == 12.35 and r.json()["model_version"] == "7"


def test_rejects_invalid_zone():
    r = client_with_model().post("/predict", json={"PULocationID": 999, "DOLocationID": 151})
    assert r.status_code == 422


def test_503_without_model(monkeypatch):
    main.state.clear()
    monkeypatch.setattr(main, "load_model", lambda: (_ for _ in ()).throw(RuntimeError("sin @best")))
    r = TestClient(main.app).post("/predict", json={"PULocationID": 43, "DOLocationID": 151})
    assert r.status_code == 503
