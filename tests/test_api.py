from fastapi.testclient import TestClient

import app as api


class DummyVectorizer:
    def transform(self, texts):
        assert len(texts) == 1
        return texts


class DummyModel:
    classes_ = ["Negative", "Neutral", "Positive"]

    def predict(self, vectors):
        return ["Positive"]

    def predict_proba(self, vectors):
        return [[0.1, 0.2, 0.7]]


def client_with_dummy_artifacts(monkeypatch):
    # Do not enter TestClient as a context manager: that would run the app
    # lifespan and replace these injected test doubles with real joblib files.
    monkeypatch.setitem(api.models, "vectorizer", DummyVectorizer())
    monkeypatch.setitem(api.models, "model", DummyModel())
    return TestClient(api.app)


def test_root_endpoint():
    client = TestClient(api.app)
    response = client.get("/")
    assert response.status_code == 200
    assert response.json()["status"] == "online"


def test_health_endpoint_reports_loaded_artifacts(monkeypatch):
    client = client_with_dummy_artifacts(monkeypatch)
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json()["artifacts_loaded"] is True


def test_predict_returns_class_and_probabilities(monkeypatch):
    client = client_with_dummy_artifacts(monkeypatch)
    response = client.post("/predict", json={"review": "A very good product"})
    assert response.status_code == 200
    body = response.json()
    assert body["predicted_sentiment"] == "Positive"
    assert body["class_probabilities"] == {
        "Negative": 0.1,
        "Neutral": 0.2,
        "Positive": 0.7,
    }
    assert body["confidence"] == 0.7


def test_predict_rejects_empty_review(monkeypatch):
    client = client_with_dummy_artifacts(monkeypatch)
    response = client.post("/predict", json={"review": "   "})
    assert response.status_code == 422


def test_predict_rejects_malformed_payload():
    client = TestClient(api.app)
    response = client.post("/predict", json={"wrong_key": "text"})
    assert response.status_code == 422


def test_clean_review_text_preserves_negation_and_punctuation():
    assert api.clean_review_text("<b>NOT good!</b> https://example.com") == "not good!"
