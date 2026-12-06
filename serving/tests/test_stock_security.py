"""Stock signal hardening: user tickers must never steer file access.

The ticker becomes part of artifact file names, and the model artifacts are
joblib (pickle) files — loading one from an attacker-chosen location is
arbitrary code execution. Before the fix, ``ticker=../EVIL`` escaped both
``data/`` and ``models/`` and unpickled ``stock-movement-ml/EVIL_*.joblib``.
These tests pin the fix at the HTTP boundary *and* inside the service.
"""
from __future__ import annotations

import pickle
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from serving.app.exceptions import InvalidInput, NotFound
from serving.app.main import create_app
from serving.app.services import ServiceRegistry, StockService, _is_within, normalise_ticker

MALICIOUS_TICKERS = ["../EVIL", "..", "*", "A?PL", "[A]", "a/b", "a\\b", "AAPL\x00", " ", "-X"]
VALID_TICKERS = ["AAPL", "aapl", "BRK-B", "BRK.B", "^GSPC", "EURUSD=X", "7203.T"]


class _Payload:
    """Pickle payload that records it was executed (benign marker file)."""

    def __init__(self, marker: Path) -> None:
        self.marker = marker

    def __reduce__(self):
        return (Path.write_text, (self.marker, "executed"))


def _stock_root_with_attacker_files(tmp_path: Path) -> tuple[Path, Path]:
    """Repo root whose stock project has attacker files *outside* data/models."""
    project = tmp_path / "stock-movement-ml"
    (project / "data").mkdir(parents=True)
    (project / "models").mkdir()
    (project / "src").mkdir()
    (project / "src" / "features.py").write_text("FEATURE_COLUMNS = []\n", encoding="utf-8")
    (project / "EVIL_x.csv").write_text("Date,Close\n2024-01-01,1\n", encoding="utf-8")
    marker = tmp_path / "PWNED.txt"
    (project / "EVIL_Random_Forest.joblib").write_bytes(pickle.dumps(_Payload(marker)))
    return tmp_path, marker


@pytest.mark.parametrize("ticker", MALICIOUS_TICKERS)
def test_api_rejects_malformed_tickers_with_422(tmp_path, ticker):
    root, marker = _stock_root_with_attacker_files(tmp_path)
    client = TestClient(create_app(registry=ServiceRegistry(root=root)))
    resp = client.get("/v1/stock/signal", params={"ticker": ticker})
    assert resp.status_code == 422
    assert not marker.exists()


@pytest.mark.parametrize("ticker", MALICIOUS_TICKERS)
def test_service_rejects_malformed_tickers_without_touching_files(tmp_path, ticker):
    root, marker = _stock_root_with_attacker_files(tmp_path)
    with pytest.raises(InvalidInput):
        StockService(root).signal(ticker)
    assert not marker.exists()


@pytest.mark.parametrize("ticker", VALID_TICKERS)
def test_real_symbols_are_accepted_and_normalised(ticker):
    assert normalise_ticker(ticker) == ticker.strip().upper()


def test_valid_ticker_without_artifacts_is_404(tmp_path):
    root, marker = _stock_root_with_attacker_files(tmp_path)
    with pytest.raises(NotFound):
        StockService(root).signal("EVIL")  # EVIL_x.csv lives outside data/
    assert not marker.exists()


@pytest.mark.parametrize("reported", ["../../outside", "x/../../y", "a\\b", "", 42, None])
def test_report_supplied_model_name_is_validated(tmp_path, reported):
    project = tmp_path / "stock-movement-ml"
    (project / "models").mkdir(parents=True)
    (project / "reports").mkdir()
    import json

    (project / "reports" / "backtest_metrics.json").write_text(
        json.dumps({"model": reported}), encoding="utf-8"
    )
    fallback = project / "models" / "AAPL_Random_Forest.joblib"
    fallback.write_bytes(b"placeholder")
    assert StockService(tmp_path)._latest_model_path("AAPL") == fallback


def test_unparseable_report_falls_back_to_defaults(tmp_path):
    project = tmp_path / "stock-movement-ml"
    (project / "models").mkdir(parents=True)
    (project / "reports").mkdir()
    (project / "reports" / "backtest_metrics.json").write_text("{not json", encoding="utf-8")
    with pytest.raises(NotFound):
        StockService(tmp_path)._latest_model_path("AAPL")


def test_is_within(tmp_path):
    inside = tmp_path / "models" / "AAPL_Random_Forest.joblib"
    assert _is_within(inside, tmp_path / "models")
    assert not _is_within(tmp_path / "models" / ".." / "x.joblib", tmp_path / "models")


# --------------------------------------------------------- real artifacts
def test_real_model_round_trip_and_cache(tmp_path, monkeypatch):
    """End-to-end with a real sklearn model: correct signal, cached load."""
    pd = pytest.importorskip("pandas")
    np = pytest.importorskip("numpy")
    joblib = pytest.importorskip("joblib")
    linear_model = pytest.importorskip("sklearn.linear_model")
    pipeline_mod = pytest.importorskip("sklearn.pipeline")
    preprocessing = pytest.importorskip("sklearn.preprocessing")

    repo_root = Path(__file__).resolve().parents[2]
    project = tmp_path / "stock-movement-ml"
    (project / "data").mkdir(parents=True)
    (project / "models").mkdir()
    (project / "src").mkdir()
    features_src = (repo_root / "stock-movement-ml" / "src" / "features.py").read_text(encoding="utf-8")
    (project / "src" / "features.py").write_text(features_src, encoding="utf-8")

    rng = np.random.default_rng(0)
    dates = pd.bdate_range("2024-01-01", periods=120)
    close = 100 + np.cumsum(rng.normal(0, 1, len(dates)))
    frame = pd.DataFrame({
        "Open": close + rng.normal(0, 0.2, len(dates)),
        "High": close + 1.0,
        "Low": close - 1.0,
        "Close": close,
        "Volume": rng.integers(1_000, 2_000, len(dates)),
    }, index=dates)
    frame.to_csv(project / "data" / "AAPL_2024-01-01_2024-06-30.csv")

    namespace: dict = {}
    exec(features_src, namespace)  # noqa: S102 - the repo's own feature module
    feats = namespace["calculate_technical_indicators"](frame).dropna()
    cols = namespace["FEATURE_COLUMNS"]
    # Same shape as stock-movement-ml/src/train.py: scaled logistic regression.
    model = pipeline_mod.make_pipeline(
        preprocessing.StandardScaler(), linear_model.LogisticRegression(max_iter=1000)
    )
    model.fit(feats[cols], (feats["Close"].shift(-1) > feats["Close"]).astype(int))
    joblib.dump(model, project / "models" / "AAPL_Logistic_Regression.joblib")

    service = StockService(tmp_path)
    loads = []
    real_load = joblib.load
    monkeypatch.setattr(joblib, "load", lambda path: loads.append(path) or real_load(path))

    first = service.signal("aapl")
    second = service.signal("AAPL")
    assert first == second
    assert first["ticker"] == "AAPL"
    assert first["model"] == "Logistic_Regression"
    assert first["signal"] in ("up", "down")
    expected = float(model.predict_proba(feats[cols].iloc[[-1]])[0][1])
    assert first["probability_up"] == round(expected, 4)
    assert len(loads) == 1  # the second request reused the cached model

    # A retrained artifact (new mtime) is picked up without a restart.
    import os
    import time

    target = project / "models" / "AAPL_Logistic_Regression.joblib"
    joblib.dump(model, target)
    later = time.time() + 5
    os.utime(target, (later, later))
    service.signal("AAPL")
    assert len(loads) == 2
