"""CLI behaviour + configuration-drift contracts."""
from __future__ import annotations

import importlib
import re
import sys
from pathlib import Path

import pytest
from src.config import RAGConfig

PROJECT = Path(__file__).resolve().parent.parent


@pytest.fixture()
def cli(monkeypatch, corpus_dir, tmp_path):
    """The CLI module, pointed at a temp corpus/index via RAG_* env vars."""
    monkeypatch.setenv("RAG_DATA_DIR", str(corpus_dir))
    monkeypatch.setenv("RAG_INDEX_DIR", str(tmp_path / "storage"))
    monkeypatch.setenv("RAG_EMBEDDING_BACKEND", "fake")
    module = importlib.import_module("main")

    def run(*argv: str) -> None:
        monkeypatch.setattr(sys, "argv", ["main.py", *argv])
        module.main()

    return module, run


def test_cli_honours_rag_env_and_flags_override(cli, monkeypatch):
    module, _ = cli
    parser_args = type("Args", (), {
        "backend": None, "provider": None, "top_k": None, "mode": None,
        "reranker": None, "no_llm": True,
    })
    monkeypatch.setenv("RAG_TOP_K", "6")
    monkeypatch.setenv("RAG_RETRIEVAL_MODE", "sparse")
    assert module.make_config(parser_args()).top_k == 6
    assert module.make_config(parser_args()).retrieval_mode == "sparse"
    overridden = parser_args()
    overridden.top_k, overridden.mode = 2, "dense"
    config = module.make_config(overridden)
    assert (config.top_k, config.retrieval_mode) == (2, "dense")


def test_build_does_not_need_an_llm(cli, monkeypatch, capsys):
    # The OpenAI provider without a key used to abort `build` before indexing.
    monkeypatch.setenv("RAG_PROVIDER", "openai")
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    _, run = cli
    run("build")
    assert "documents=2" in capsys.readouterr().out


def test_info_reports_missing_stale_and_ok(cli, monkeypatch, capsys):
    _, run = cli
    run("info")
    assert "build" in capsys.readouterr().out          # missing
    run("build")
    capsys.readouterr()
    run("info")
    assert '"chunks"' in capsys.readouterr().out        # ok -> stats JSON
    monkeypatch.setenv("RAG_CHUNK_SIZE", "300")
    run("info")
    out = capsys.readouterr().out
    assert "chunk_size" in out and '"chunks"' not in out  # stale + reason


def test_build_if_stale_is_a_no_op_when_current(cli, capsys):
    _, run = cli
    run("build")
    capsys.readouterr()
    run("build", "--if-stale")
    assert "nothing to do" in capsys.readouterr().out


def test_reranker_choices_include_lexical(cli, capsys):
    _, run = cli
    run("--no-llm", "--reranker", "lexical", "ask", "بیش‌برازش چیست؟")
    assert "Sources:" in capsys.readouterr().out


# ------------------------------------------------------- configuration drift
def test_env_example_embedding_model_matches_the_config_default():
    text = (PROJECT / ".env.example").read_text(encoding="utf-8")
    match = re.search(r"^RAG_EMBEDDING_MODEL=(\S+)$", text, re.M)
    assert match and match.group(1) == RAGConfig().embedding_model


def test_streamlit_app_takes_defaults_from_the_config():
    source = (PROJECT / "app.py").read_text(encoding="utf-8")
    assert "RAGConfig.from_env()" in source
    assert not re.search(r"multilingual-e5-(base|large)", source)
