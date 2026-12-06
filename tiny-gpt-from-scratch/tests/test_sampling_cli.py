"""Sampling edge cases, CLI guards and the vendored-Space drift guard."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest
from src.model import TinyGPT

PROJECT = Path(__file__).resolve().parent.parent
SPACE_SRC = PROJECT.parent / "hf-space-tiny-gpt" / "src"


def _model(vocab: int = 20) -> TinyGPT:
    np.random.seed(0)
    return TinyGPT(vocab, dim=12, n_layers=1, n_heads=2, max_t=8)


def test_top_k_larger_than_vocab_means_no_truncation():
    model = _model(vocab=20)
    # used to raise IndexError: index -50 is out of bounds for axis 0 with size 20
    wide = model.sample([1, 2], n_new=12, top_k=50, rng=np.random.default_rng(3))
    full = model.sample([1, 2], n_new=12, top_k=None, rng=np.random.default_rng(3))
    assert wide == full


def test_top_k_equal_to_vocab_matches_no_truncation():
    model = _model(vocab=20)
    a = model.sample([4], n_new=10, top_k=20, rng=np.random.default_rng(9))
    b = model.sample([4], n_new=10, top_k=0, rng=np.random.default_rng(9))
    assert a == b


def test_empty_prompt_is_a_clear_error():
    with pytest.raises(ValueError, match="at least one token"):
        _model().sample([], n_new=3)


def test_negative_top_k_is_rejected():
    with pytest.raises(ValueError, match="top_k"):
        _model().sample([1], n_new=3, top_k=-1)


@pytest.mark.parametrize("name", ["autograd.py", "model.py", "tokenizer.py"])
def test_space_vendors_an_identical_copy(name):
    """The static Space runs these exact files in Pyodide; they must not drift."""
    assert (SPACE_SRC / name).read_bytes() == (PROJECT / "src" / name).read_bytes()


# ------------------------------------------------------------------ CLIs
def _run_cli(module, argv, monkeypatch):
    monkeypatch.setattr(sys, "argv", ["prog", *argv])
    with pytest.raises(SystemExit) as excinfo:
        module.main()
    return excinfo.value.code


def test_generate_without_checkpoint_exits_with_guidance(monkeypatch, tmp_path, capsys):
    from src import generate

    monkeypatch.setattr(generate, "ARTIFACTS", tmp_path)
    assert _run_cli(generate, [], monkeypatch) == 2
    assert "python -m src.train" in capsys.readouterr().err


def test_generate_with_out_of_vocabulary_prompt_exits_with_guidance(monkeypatch, tmp_path, capsys):
    from src import generate
    from src.tokenizer import CharTokenizer

    model, tok = _model(vocab=3), CharTokenizer("abc")
    monkeypatch.setattr(generate, "ARTIFACTS", tmp_path)
    (tmp_path / "params.npz").write_bytes(b"present")
    monkeypatch.setattr(generate, "load_model", lambda artifacts=None: (model, tok))
    assert _run_cli(generate, ["--prompt", "@@@"], monkeypatch) == 2
    err = capsys.readouterr().err
    assert "vocabulary" in err and "'@'" in err


@pytest.mark.parametrize("flag", ["--steps", "--log-every", "--block", "--heads"])
def test_train_rejects_non_positive_arguments(monkeypatch, flag):
    from src import train

    assert _run_cli(train, [flag, "0"], monkeypatch) == 2


def test_generate_end_to_end_with_the_committed_space_checkpoint(monkeypatch, capsys):
    """Real 249k-param checkpoint; top-k above the vocabulary must just work."""
    from src import generate

    monkeypatch.setattr(generate, "ARTIFACTS", PROJECT.parent / "hf-space-tiny-gpt" / "model")
    monkeypatch.setattr(sys, "argv", ["generate", "--prompt", "یادگیری ماشین",
                                      "--chars", "40", "--top-k", "500", "--seed", "7"])
    generate.main()
    out = capsys.readouterr().out.strip()
    assert out.startswith("یادگیری ماشین") and len(out) == len("یادگیری ماشین") + 40
