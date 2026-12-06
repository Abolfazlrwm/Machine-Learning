"""Lazy service registry binding the three ML projects to the API.

Design goals
------------
* **Fail loud, degrade clean.** Every service reports whether its local
  artifacts (model / index / dataset) exist. Missing artifacts surface as a
  503 with a actionable hint instead of a stack trace.
* **Lazy singletons.** Heavy objects (RAG pipeline, sklearn models) are built
  on first use behind a lock, so importing this module stays cheap and CI
  never needs the heavy stack.
* **No package-name collisions.** ``rag-farsi-assistant/src`` and
  ``stock-movement-ml/src`` are both packages named ``src`` — the RAG one is
  imported normally (once), stock modules are loaded by file path via
  ``importlib`` to avoid the clash.

Environment variables:
    ML_REPO_ROOT            repo root (default: auto-detected)
    SERVING_API_KEY         if set, /v1 endpoints require X-API-Key
    RAG_*                   all knobs of the RAG assistant (see its .env.example)
"""
from __future__ import annotations

import glob
import importlib.util
import json
import logging
import os
import re
import sys
import threading
import time
from dataclasses import dataclass
from pathlib import Path

from .exceptions import InvalidInput, NotFound, ServiceUnavailable, UpstreamError

logger = logging.getLogger("serving")


def repo_root() -> Path:
    """Repo root: ``ML_REPO_ROOT`` or two levels above this file."""
    env = os.environ.get("ML_REPO_ROOT")
    return Path(env).resolve() if env else Path(__file__).resolve().parents[2]


# ----------------------------------------------------------------- helpers
def _module_from_file(name: str, path: Path):
    """Import a single .py file under a unique module name (no package clash)."""
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:  # pragma: no cover - defensive
        raise ImportError(f"cannot load module {name} from {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


@dataclass
class ServiceStatus:
    available: bool
    detail: str


class BaseLazyService:
    """Common lazy-initialisation + status plumbing."""

    name = "base"

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._ready = False
        self._built_at: float | None = None

    def available(self) -> ServiceStatus:
        """Cheap filesystem/stdlib probe — no heavy imports, no locks."""
        raise NotImplementedError

    def _build(self) -> None:
        """Construct the heavyweight backing object (called under lock)."""
        raise NotImplementedError

    def ensure_ready(self) -> None:
        if self._ready:
            return
        with self._lock:
            if self._ready:
                return
            self._build()
            self._ready = True
            self._built_at = time.monotonic()


# --------------------------------------------------------------------- RAG
class RAGService(BaseLazyService):
    """Persian RAG assistant: retrieval + (optional) grounded generation."""

    name = "rag"

    def __init__(self, root: Path) -> None:
        super().__init__()
        self._root = root
        self._project = root / "rag-farsi-assistant"
        self._pipeline = None
        self._retrieval_mode = "unknown"

    def available(self) -> ServiceStatus:
        if not (self._project / "src" / "config.py").exists():
            return ServiceStatus(False, "rag-farsi-assistant source not found")
        has_index = (self._project / "storage" / "meta.json").exists()
        has_corpus = any((self._project / "data").glob("*.txt"))
        if not (has_index or has_corpus):
            return ServiceStatus(False, "no index and no corpus documents")
        backend = os.environ.get("RAG_EMBEDDING_BACKEND", "sentence-transformers")
        if backend == "sentence-transformers" and importlib.util.find_spec(
            "sentence_transformers"
        ) is None:
            return ServiceStatus(
                False,
                "embedding backend 'sentence-transformers' not installed "
                "(set RAG_EMBEDDING_BACKEND=fake for a smoke deployment)",
            )
        return ServiceStatus(True, f"index={has_index}, corpus={has_corpus}")

    def ensure_ready(self) -> None:
        """Probe availability first so a known-missing backend is a clean 503.

        Without the probe every request re-ran a doomed import attempt.
        """
        if self._ready:
            return
        status = self.available()
        if not status.available:
            raise ServiceUnavailable(
                f"RAG assistant unavailable: {status.detail}",
                hint="build the index (python main.py build), install "
                     "serving/requirements-docker.txt, or set "
                     "RAG_EMBEDDING_BACKEND=fake for a smoke deployment",
            )
        super().ensure_ready()

    def _build(self) -> None:
        project = str(self._project)
        if project not in sys.path:  # once — failed builds used to re-insert it per request
            sys.path.insert(0, project)
        try:
            from src.config import RAGConfig  # noqa: E402  (path set above)
            from src.llm.factory import create_provider  # noqa: E402
            from src.pipeline import RAGPipeline  # noqa: E402
        except ImportError as exc:  # pragma: no cover - depends on deployment
            raise ServiceUnavailable(
                f"cannot import the RAG assistant: {exc}",
                hint="deploy with the full image (serving/requirements-docker.txt)",
            ) from exc

        try:
            config = RAGConfig.from_env()
        except ValueError as exc:
            raise ServiceUnavailable(
                f"invalid RAG configuration: {exc}",
                hint="fix the RAG_* environment variables (see rag-farsi-assistant/.env.example)",
            ) from exc
        try:
            config.ensure_dirs()
            self._retrieval_mode = config.retrieval_mode
            provider = None
            try:
                provider = create_provider(config)
            except Exception:  # noqa: BLE001 - generation is optional
                logger.warning(
                    "LLM provider %r unavailable; serving extractive answers",
                    config.provider, exc_info=True,
                )
                provider = None  # extractive fallback keeps the API useful
            pipeline = RAGPipeline(config, llm=provider)
            pipeline.ensure_index()
            self._pipeline = pipeline
        except ImportError as exc:
            # Heavy backend missing (e.g. sentence-transformers not installed)
            # -> the clean-degradation contract is a 503, not a stack trace.
            raise ServiceUnavailable(
                f"RAG assistant is missing a required backend: {exc}",
                hint="install serving/requirements-docker.txt or set "
                     "RAG_EMBEDDING_BACKEND=fake for a smoke deployment",
            ) from exc

    @staticmethod
    def _upstream_error(exc: Exception) -> UpstreamError:
        """Wrap a provider failure without leaking its text to API clients.

        Provider exceptions carry internal hostnames, URLs and sometimes
        account details; the full exception goes to the server log, the
        client gets the exception class and an actionable hint.
        """
        logger.warning("RAG generation failed", exc_info=exc)
        return UpstreamError(
            f"generation failed ({type(exc).__name__})",
            hint="check the LLM provider (RAG_PROVIDER / Ollama / OpenAI key); "
                 "details are in the server log",
        )

    def ask(self, question: str, top_k: int | None = None) -> dict:
        """Return {question, answer, sources, retrieval_mode} — raises on failure."""
        self.ensure_ready()
        if self._pipeline is None:  # pragma: no cover - guaranteed by ensure_ready()
            raise ServiceUnavailable("RAG pipeline failed to initialise")
        try:
            result = self._pipeline.answer(question, top_k=top_k)
        except ServiceUnavailable:
            raise
        except Exception as exc:  # noqa: BLE001 - LLM/network failures land here
            raise self._upstream_error(exc) from exc
        return {
            "question": result.question,
            "answer": result.answer,
            "sources": [vars(s) for s in result.sources],
            "retrieval_mode": self._retrieval_mode,
            "meta": dict(getattr(result, "meta", {}) or {}),
        }

    def ask_stream(self, question: str, top_k: int | None = None):
        """Yield the pipeline's streaming events as plain dicts.

        Same failure contract as :meth:`ask`. Callers that need a real HTTP
        status for a missing backend must call :meth:`ensure_ready` *before*
        starting the response (the router does): this is a generator, so
        anything raised here surfaces only after the 200 is committed.
        LLM/network failures surface as ``UpstreamError`` mid-stream — the
        router turns that into an SSE ``error`` event instead of a dropped
        connection. ``sources`` events have their
        :class:`~src.pipeline.Source` dataclasses converted to dicts so the
        events are JSON-serialisable all the way to the wire.
        """
        self.ensure_ready()
        if self._pipeline is None:  # pragma: no cover - guaranteed by ensure_ready()
            raise ServiceUnavailable("RAG pipeline failed to initialise")
        try:
            for event in self._pipeline.answer_stream(question, top_k=top_k):
                if event["type"] == "sources":
                    event = dict(event)
                    event["sources"] = [vars(s) for s in event["sources"]]
                yield event
        except ServiceUnavailable:
            raise
        except Exception as exc:  # noqa: BLE001 - LLM/network failures land here
            raise self._upstream_error(exc) from exc


# --------------------------------------------------------------------- SMS
class SmsService(BaseLazyService):
    """TF-IDF + LogisticRegression spam classifier (sms-spam project).

    Preprocessing is the *training* code itself (``sms-spam/src/preprocess.py``,
    loaded by file path): a hand-maintained copy here silently fell back to
    "no stop-word removal, no lemmatisation" whenever NLTK or its corpora were
    missing — which was always the case in the Docker image — and measurably
    degraded predictions (holdout accuracy 0.975 -> 0.969, spam recall
    0.84 -> 0.79). Missing NLTK data is now a loud 503, never a silent skew.
    """

    name = "sms"
    _RUNTIME_MODULES = ("joblib", "sklearn", "nltk")
    _NLTK_CORPORA = ("stopwords", "wordnet")

    def __init__(self, root: Path) -> None:
        super().__init__()
        self._project = root / "sms-spam"
        self._model_path = self._project / "artifacts" / "spam_classifier.pkl"
        self._model = None
        self._clean_text = None
        self._version = "unavailable"

    def available(self) -> ServiceStatus:
        if not self._model_path.exists():
            return ServiceStatus(
                False,
                "sms-spam/artifacts/spam_classifier.pkl not found — train it with "
                "`python -m src.train --train data/spam.csv`",
            )
        missing = [m for m in self._RUNTIME_MODULES if importlib.util.find_spec(m) is None]
        if missing:
            return ServiceStatus(
                False,
                f"runtime dependencies not installed: {', '.join(missing)} "
                "(install serving/requirements-docker.txt)",
            )
        return ServiceStatus(True, str(self._model_path.name))

    def _build(self) -> None:
        status = self.available()
        if not status.available:
            raise ServiceUnavailable(
                f"spam classifier unavailable: {status.detail}",
                hint="install serving/requirements-docker.txt; train with "
                     "`python -m src.train --train data/spam.csv` in sms-spam/",
            )
        preprocess = _module_from_file(
            "sms_preprocess_serving", self._project / "src" / "preprocess.py"
        )
        missing = [c for c in self._NLTK_CORPORA if not preprocess.corpus_installed(c)]
        if missing:
            raise ServiceUnavailable(
                f"NLTK corpora missing: {', '.join(missing)} — predictions would "
                "not match the training preprocessing",
                hint="python -m nltk.downloader " + " ".join(self._NLTK_CORPORA),
            )
        preprocess.ensure_nltk()  # corpora verified above: loads, never downloads

        import joblib  # lazy: only needed when the service is actually used

        self._clean_text = preprocess.clean_text
        self._model = joblib.load(self._model_path)
        self._version = "tfidf-logreg-gridsearchcv"
        self._warn_on_toolchain_drift()

    def _warn_on_toolchain_drift(self) -> None:
        """Log loudly when the runtime scikit-learn differs from the trainer's.

        Pickled estimators are only guaranteed with the version that wrote
        them; train.py records it in ``spam_classifier.meta.json``.
        """
        meta_path = self._model_path.with_name(f"{self._model_path.stem}.meta.json")
        try:
            trained_with = json.loads(meta_path.read_text(encoding="utf-8")).get("sklearn_version")
        except (OSError, ValueError, AttributeError):
            logger.warning("SMS model has no readable provenance file (%s)", meta_path.name)
            return
        import sklearn

        if str(trained_with).split(".")[:2] != sklearn.__version__.split(".")[:2]:
            logger.warning(
                "SMS model was trained with scikit-learn %s but %s is installed; "
                "retrain it (python -m src.train --train data/spam.csv) or pin scikit-learn",
                trained_with, sklearn.__version__,
            )

    def clean_text(self, text: str) -> str:
        """The exact preprocessing the model was trained with."""
        self.ensure_ready()
        if self._clean_text is None:  # pragma: no cover - guaranteed by ensure_ready()
            raise ServiceUnavailable("spam classifier failed to initialise")
        return self._clean_text(text)

    def classify(self, text: str) -> dict:
        result = self.classify_batch([text])
        return {**result["results"][0], "model_version": result["model_version"]}

    def classify_batch(self, texts: list[str]) -> dict:
        """Clean every text, then score them in a single vectorised model call."""
        cleaned = [self.clean_text(text) for text in texts]
        if self._model is None:  # pragma: no cover - guaranteed by ensure_ready()
            raise ServiceUnavailable("spam classifier failed to initialise")
        probabilities = self._model.predict_proba(cleaned)[:, 1]
        return {
            "results": [
                {"label": "spam" if p >= 0.5 else "ham", "probability_spam": round(float(p), 4)}
                for p in probabilities
            ],
            "model_version": self._version,
        }


# ------------------------------------------------------------------- stock
# Canonical (upper-case) form of schemas.TICKER_PATTERN — enforced again here
# so the service is safe even when called without the HTTP layer.
_TICKER_RE = re.compile(r"[A-Z0-9^][A-Z0-9.=^-]{0,9}")
# Model names come from reports/backtest_metrics.json; same rule as the
# file names the pipeline writes (Random_Forest, XGBoost, ...).
_MODEL_NAME_RE = re.compile(r"[A-Za-z0-9_]{1,64}")


def normalise_ticker(ticker: str) -> str:
    """Upper-case + validate a ticker; raises :class:`InvalidInput` otherwise."""
    symbol = ticker.strip().upper()
    if not _TICKER_RE.fullmatch(symbol):
        raise InvalidInput(
            f"invalid ticker symbol {ticker!r}",
            hint="use a market symbol such as AAPL, BRK-B or ^GSPC "
                 "(1-10 characters: letters, digits and . - = ^)",
        )
    return symbol


def _is_within(path: Path, directory: Path) -> bool:
    """True when ``path`` resolves to a location inside ``directory``."""
    try:
        return path.resolve().is_relative_to(directory.resolve())
    except OSError:
        return False


class StockService(BaseLazyService):
    """Serve persisted walk-forward models for movement signals.

    Security model: the ticker is user input that becomes part of file
    names. It is validated against a strict symbol grammar, glob-escaped,
    and every resolved artifact path must stay inside ``data/`` or
    ``models/`` — a ``joblib.load`` (pickle) outside those folders would be
    arbitrary code execution.
    """

    name = "stock"
    _RUNTIME_MODULES = ("pandas", "joblib", "sklearn")

    def __init__(self, root: Path) -> None:
        super().__init__()
        self._project = root / "stock-movement-ml"
        self._data_dir = self._project / "data"
        self._models_dir = self._project / "models"
        self._features_mod = None
        # Unpickling a forest costs far more than predicting with it, and the
        # feature frame only changes when the CSV does: both are cached and
        # keyed by (path, mtime_ns), so retraining is picked up automatically.
        self._cache_lock = threading.Lock()
        self._model_cache: dict[Path, tuple[int, object]] = {}
        self._feature_cache: dict[Path, tuple[int, object, object]] = {}

    # -- probes ----------------------------------------------------------
    def _tickers_with_artifacts(self) -> list[str]:
        if not (self._data_dir.exists() and self._models_dir.exists()):
            return []
        tickers = {p.name.split("_")[0].upper() for p in self._data_dir.glob("*_*.csv")}
        modelled = {p.name.split("_")[0].upper() for p in self._models_dir.glob("*_*.joblib")}
        return sorted(tickers & modelled)

    def available(self) -> ServiceStatus:
        missing = [m for m in self._RUNTIME_MODULES if importlib.util.find_spec(m) is None]
        if missing:
            return ServiceStatus(
                False,
                f"runtime dependencies not installed: {', '.join(missing)} "
                "(install serving/requirements-docker.txt)",
            )
        tickers = self._tickers_with_artifacts()
        if tickers:
            return ServiceStatus(True, f"tickers={','.join(tickers)}")
        return ServiceStatus(
            False,
            "no cached data + persisted models — run `python main.py --ticker AAPL`",
        )

    def _load_features_module(self):
        if self._features_mod is None:
            features_file = self._project / "src" / "features.py"
            if not features_file.exists():
                raise ServiceUnavailable("stock-movement-ml source not found")
            self._features_mod = _module_from_file(
                "stock_features_serving", features_file
            )
        return self._features_mod

    def _build(self) -> None:
        # Pre-import the (pandas-only) feature module; models load lazily.
        try:
            self._load_features_module()
        except ImportError as exc:
            raise ServiceUnavailable(
                f"stock service is missing a runtime dependency: {exc.name or exc}",
                hint="install serving/requirements-docker.txt",
            ) from exc

    # -- artifact lookup --------------------------------------------------
    def _latest_csv(self, ticker: str) -> Path:
        csvs = [
            p for p in self._data_dir.glob(f"{glob.escape(ticker)}_*.csv")
            if _is_within(p, self._data_dir)
        ]
        if not csvs:
            raise NotFound(
                f"no cached OHLCV data for {ticker!r}",
                hint="run the stock pipeline first: python main.py --ticker AAPL",
            )
        return max(csvs, key=lambda p: p.stat().st_mtime_ns)

    def _latest_model_path(self, ticker: str) -> Path:
        best_name = None
        report = self._project / "reports" / "backtest_metrics.json"
        if report.exists():
            try:
                reported = json.loads(report.read_text(encoding="utf-8")).get("model")
            except (OSError, ValueError, AttributeError):
                reported = None
            if isinstance(reported, str) and _MODEL_NAME_RE.fullmatch(reported):
                best_name = reported
        names = [best_name] if best_name else []
        names += ["Random_Forest", "XGBoost", "Logistic_Regression"]
        for name in names:
            candidate = self._models_dir / f"{ticker}_{name}.joblib"
            if candidate.is_file() and _is_within(candidate, self._models_dir):
                return candidate
        raise NotFound(
            f"no persisted model for ticker {ticker!r}",
            hint="run the stock pipeline first: python main.py --ticker AAPL",
        )

    # -- cached loading ---------------------------------------------------
    def _load_model(self, path: Path):
        mtime = path.stat().st_mtime_ns
        cached = self._model_cache.get(path)
        if cached is not None and cached[0] == mtime:
            return cached[1]
        with self._cache_lock:
            cached = self._model_cache.get(path)
            if cached is not None and cached[0] == mtime:
                return cached[1]
            import joblib

            try:
                model = joblib.load(path)
            except ModuleNotFoundError as exc:
                raise ServiceUnavailable(
                    f"model {path.name} needs a package that is not installed: {exc.name}",
                    hint="install serving/requirements-docker.txt",
                ) from exc
            except Exception as exc:  # noqa: BLE001 - corrupt/incompatible artifact
                logger.exception("cannot load stock model %s", path.name)
                raise ServiceUnavailable(
                    f"model artifact {path.name} could not be loaded",
                    hint="re-run the stock pipeline to regenerate it",
                ) from exc
            self._model_cache[path] = (mtime, model)
            return model

    def _latest_features(self, csv_path: Path):
        """``(feature_row_frame, as_of)`` for the newest usable row of a CSV."""
        mtime = csv_path.stat().st_mtime_ns
        cached = self._feature_cache.get(csv_path)
        if cached is not None and cached[0] == mtime:
            return cached[1], cached[2]
        import pandas as pd

        features_mod = self._load_features_module()
        raw = pd.read_csv(csv_path, index_col=0, parse_dates=True)
        features = features_mod.calculate_technical_indicators(raw)
        feature_cols = features_mod.FEATURE_COLUMNS
        usable = features.dropna(subset=feature_cols)
        if usable.empty:
            raise ServiceUnavailable(
                "not enough history to compute technical indicators",
                hint="fetch a longer period (main.py --start 2018-01-01)",
            )
        row, as_of = usable[feature_cols].iloc[[-1]], usable.index[-1]
        with self._cache_lock:
            self._feature_cache[csv_path] = (mtime, row, as_of)
        return row, as_of

    # -- inference -------------------------------------------------------
    def signal(self, ticker: str) -> dict:
        # Guards first: the 404/422 paths must work in the lean runtime
        # where joblib/pandas are intentionally absent (CI, slim images) —
        # heavy imports only happen once artifacts exist.
        symbol = normalise_ticker(ticker)
        csv_path = self._latest_csv(symbol)
        model_path = self._latest_model_path(symbol)
        status = self.available()
        if not status.available:
            raise ServiceUnavailable(status.detail, hint="install serving/requirements-docker.txt")
        self.ensure_ready()

        row, as_of = self._latest_features(csv_path)
        model = self._load_model(model_path)
        prob_up = float(model.predict_proba(row)[0][1])
        return {
            "ticker": symbol,
            "signal": "up" if prob_up >= 0.5 else "down",
            "probability_up": round(prob_up, 4),
            "model": model_path.stem.removeprefix(f"{symbol}_"),
            "as_of": as_of,
        }


# ---------------------------------------------------------------- registry
class ServiceRegistry:
    """Owns the three lazy services and exposes health probing."""

    def __init__(self, root: Path | None = None) -> None:
        self._root = root or repo_root()
        self._rag = RAGService(self._root)
        self._sms = SmsService(self._root)
        self._stock = StockService(self._root)
        self.started_at = time.monotonic()

    @property
    def rag(self) -> RAGService:
        return self._rag

    @property
    def sms(self) -> SmsService:
        return self._sms

    @property
    def stock(self) -> StockService:
        return self._stock

    def statuses(self) -> dict[str, str]:
        return {
            "rag": "available" if self._rag.available().available else "unavailable",
            "sms": "available" if self._sms.available().available else "unavailable",
            "stock": "available" if self._stock.available().available else "unavailable",
        }
