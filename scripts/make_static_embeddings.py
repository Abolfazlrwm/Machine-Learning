#!/usr/bin/env python3
"""Rebuild hf-space-static/embeddings.json — the browser RAG demo's index.

The static Space (``hf-space-static/``) ranks passages inside the visitor's
browser: it embeds the *query* with Transformers.js
(``Xenova/multilingual-e5-small``, the ONNX port of E5-small) and needs the
*passage* vectors precomputed. This script produces them with the same
model in Python, using the chunking of the Gradio Space (``hf-space/app.py``)
so both demos cite identical passages.

    pip install sentence-transformers
    python scripts/make_static_embeddings.py            # rewrite the bundle
    python scripts/make_static_embeddings.py --check    # verify it is current

``--check`` exits 1 when the committed bundle no longer matches the corpus
(chunk titles/texts) or the model (row cosine below 0.9999) — e.g. after a
document was edited. The chunk half of that check also runs in CI without
the model (rag-farsi-assistant/tests/test_static_bundle.py).
"""
from __future__ import annotations

import argparse
import json
import sys
import unicodedata
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_DATA = ROOT / "rag-farsi-assistant" / "data"
DEFAULT_OUT = ROOT / "hf-space-static" / "embeddings.json"
PASSAGE_MODEL = "intfloat/multilingual-e5-small"   # Python weights used here
BROWSER_MODEL = "Xenova/multilingual-e5-small"     # ONNX port the browser loads
QUERY_PREFIX = "query: "                            # E5 asymmetric prefixes
PASSAGE_PREFIX = "passage: "
CHUNK_CHARS, CHUNK_OVERLAP, MIN_CHUNK_CHARS = 700, 150, 80  # = hf-space/app.py


def normalise(text: str) -> str:
    """NFC + Arabic Yeh/Keh -> Persian forms (same rules as both Spaces)."""
    text = unicodedata.normalize("NFC", text)
    return text.replace("\u064a", "\u06cc").replace("\u0643", "\u06a9")


def chunk_corpus(data_dir: Path = DEFAULT_DATA) -> list[dict]:
    """Fixed-window character chunks exactly as the Gradio Space builds them."""
    chunks: list[dict] = []
    for path in sorted(Path(data_dir).glob("*.txt")):
        text = normalise(path.read_text(encoding="utf-8"))
        for start in range(0, len(text), CHUNK_CHARS - CHUNK_OVERLAP):
            part = text[start:start + CHUNK_CHARS].strip()
            if len(part) < MIN_CHUNK_CHARS:
                break
            chunks.append({"title": path.stem, "text": part})
    return chunks


def embed_passages(chunks: list[dict], model_name: str = PASSAGE_MODEL):
    """Unit-norm passage vectors (lazy heavy import)."""
    from sentence_transformers import SentenceTransformer

    model = SentenceTransformer(model_name)
    return model.encode(
        [PASSAGE_PREFIX + c["text"] for c in chunks],
        normalize_embeddings=True,
        convert_to_numpy=True,
        show_progress_bar=False,
    )


def build_bundle(chunks: list[dict], vectors) -> dict:
    return {
        "model": BROWSER_MODEL,
        "prefix": QUERY_PREFIX,
        "dim": int(vectors.shape[1]),
        "chunks": chunks,
        "matrix": [[round(float(x), 5) for x in row] for row in vectors],
    }


def check(out: Path, chunks: list[dict], vectors) -> list[str]:
    """Differences between the committed bundle and a fresh build."""
    import numpy as np

    problems: list[str] = []
    bundle = json.loads(out.read_text(encoding="utf-8"))
    if bundle.get("chunks") != chunks:
        problems.append("chunk titles/texts differ from the corpus")
    matrix = np.asarray(bundle.get("matrix", []), dtype="float32")
    if matrix.shape != vectors.shape:
        problems.append(f"matrix shape {matrix.shape} != expected {vectors.shape}")
    else:
        cosine = (matrix * vectors).sum(1) / (
            np.linalg.norm(matrix, axis=1) * np.linalg.norm(vectors, axis=1)
        )
        if float(cosine.min()) < 0.9999:
            problems.append(f"passage vectors drifted (min cosine {cosine.min():.5f})")
    for key, expected in (("model", BROWSER_MODEL), ("prefix", QUERY_PREFIX)):
        if bundle.get(key) != expected:
            problems.append(f"{key} is {bundle.get(key)!r}, expected {expected!r}")
    return problems


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA, help="corpus folder (*.txt)")
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT, help="bundle to write/check")
    parser.add_argument("--model", default=PASSAGE_MODEL, help="sentence-transformers model id")
    parser.add_argument("--check", action="store_true", help="verify instead of writing")
    args = parser.parse_args()

    chunks = chunk_corpus(args.data)
    if not chunks:
        sys.exit(f"no *.txt documents with text under {args.data}")
    vectors = embed_passages(chunks, args.model)
    if args.check:
        problems = check(args.out, chunks, vectors)
        for problem in problems:
            print(f"stale: {problem}", file=sys.stderr)
        if problems:
            sys.exit(1)
        print(f"{args.out} is up to date ({len(chunks)} chunks)")
        return
    bundle = build_bundle(chunks, vectors)
    args.out.write_text(json.dumps(bundle, ensure_ascii=False), encoding="utf-8")
    print(f"wrote {args.out} ({len(chunks)} chunks x {bundle['dim']} dims)")


if __name__ == "__main__":
    main()
