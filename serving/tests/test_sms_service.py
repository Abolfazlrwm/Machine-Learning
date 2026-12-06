"""SMS service: training/serving parity and the fail-loud contract."""
from __future__ import annotations

import csv
import importlib.util
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from serving.app import services as services_module
from serving.app.exceptions import ServiceUnavailable
from serving.app.main import create_app
from serving.app.services import ServiceRegistry, SmsService

REPO_ROOT = Path(__file__).resolve().parents[2]
SMS_PROJECT = REPO_ROOT / "sms-spam"


def _training_clean_text():
    """The preprocessing module exactly as the training pipeline imports it."""
    spec = importlib.util.spec_from_file_location(
        "sms_preprocess_training", SMS_PROJECT / "src" / "preprocess.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.clean_text


def _sample_messages(n: int = 300) -> list[str]:
    with (SMS_PROJECT / "data" / "spam.csv").open(encoding="latin-1", newline="") as handle:
        rows = list(csv.reader(handle))[1:]
    return [row[1] for row in rows[:n]]


def _require_full_runtime():
    for module in ("joblib", "sklearn", "nltk"):
        pytest.importorskip(module)
    spec = importlib.util.spec_from_file_location("sms_pre_probe", SMS_PROJECT / "src" / "preprocess.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    for corpus in ("stopwords", "wordnet"):
        if not module.corpus_installed(corpus):
            pytest.skip(f"NLTK corpus {corpus!r} not downloaded")


def test_serving_preprocessing_matches_training_exactly():
    _require_full_runtime()
    service = SmsService(REPO_ROOT)
    training_clean = _training_clean_text()
    for message in _sample_messages():
        assert service.clean_text(message) == training_clean(message), message


def test_served_probabilities_match_the_offline_pipeline():
    _require_full_runtime()
    import joblib

    model = joblib.load(SMS_PROJECT / "artifacts" / "spam_classifier.pkl")
    training_clean = _training_clean_text()
    service = SmsService(REPO_ROOT)
    for message in _sample_messages(50):
        expected = float(model.predict_proba([training_clean(message)])[0][1])
        assert service.classify(message)["probability_spam"] == round(expected, 4)


def test_known_spam_is_classified_as_spam():
    _require_full_runtime()
    result = SmsService(REPO_ROOT).classify(
        "WINNER!! You have won a 1000 cash prize. Call 09061701461 to claim now"
    )
    assert result["label"] == "spam"


def test_missing_runtime_dependency_is_unavailable_not_500(monkeypatch):
    real_find_spec = importlib.util.find_spec

    def fake_find_spec(name, *args, **kwargs):
        return None if name == "nltk" else real_find_spec(name, *args, **kwargs)

    monkeypatch.setattr(services_module.importlib.util, "find_spec", fake_find_spec)
    client = TestClient(create_app(registry=ServiceRegistry(root=REPO_ROOT)))
    assert client.get("/v1/health").json()["services"]["sms"] == "unavailable"
    resp = client.post("/v1/sms/classify", json={"text": "WIN a free prize"})
    assert resp.status_code == 503
    assert resp.json()["error"]["code"] == "SERVICE_UNAVAILABLE"
    assert "nltk" in resp.json()["error"]["message"]


def test_missing_nltk_corpora_fail_loud(monkeypatch):
    nltk = pytest.importorskip("nltk")
    for module in ("joblib", "sklearn"):
        pytest.importorskip(module)

    def missing(_resource):
        raise LookupError("not downloaded")

    monkeypatch.setattr(nltk.data, "find", missing)
    with pytest.raises(ServiceUnavailable) as excinfo:
        SmsService(REPO_ROOT).classify("hello")
    assert "nltk.downloader" in (excinfo.value.hint or "")
