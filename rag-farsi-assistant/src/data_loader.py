"""Load documents from a directory into Document objects.

Supported formats: plain text / markdown (``.txt`` / ``.md``) and PDF
(``.pdf``, via the optional ``pypdf`` dependency — imported lazily so a
text-only install keeps working).
"""
from __future__ import annotations

import hashlib
import sys
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

SUPPORTED_EXTENSIONS = {".txt", ".md", ".pdf"}


@dataclass
class Document:
    doc_id: str      # stable id, e.g. "01_machine_learning_basics"
    title: str       # human-readable, derived from file name
    text: str
    source: str      # original file path (as string)


def _read_pdf(path: Path) -> str:
    """Extract per-page text from a PDF, pages joined by blank lines.

    ``pypdf`` is imported lazily: text-only users never pay for it. A PDF
    whose pages yield no text (scans, image-only) produces an empty string
    and the caller skips it with a visible warning — silently indexing an
    empty document would look like a retrieval bug later.
    """
    try:
        from pypdf import PdfReader
    except ImportError as err:
        raise ImportError(
            f"{path.name}: reading .pdf files needs pypdf — "
            "install it with `pip install pypdf`"
        ) from err

    reader = PdfReader(str(path))
    pages = [(page.extract_text() or "").strip() for page in reader.pages]
    return "\n\n".join(page for page in pages if page)


def load_documents(data_dir: str | Path) -> list[Document]:
    """Read every supported file in *data_dir* (non-recursive, sorted by name)."""
    data_dir = Path(data_dir)
    if not data_dir.exists():
        raise FileNotFoundError(f"Data directory not found: {data_dir}")

    paths = [
        path for path in sorted(data_dir.iterdir())
        if path.is_file() and path.suffix.lower() in SUPPORTED_EXTENSIONS
    ]
    # Chunk ids derive from doc ids, and retrieval fuses rankings by chunk id:
    # `guide.md` + `guide.pdf` must not both become "guide" (their chunks
    # would silently merge). Only colliding stems get the extension.
    stem_counts = Counter(path.stem for path in paths)

    documents: list[Document] = []
    for path in paths:
        if path.suffix.lower() == ".pdf":
            text = _read_pdf(path).strip()
            if not text:
                print(
                    f"warning: {path.name} has no extractable text "
                    "(scanned/image-only PDF?) — skipped",
                    file=sys.stderr,
                )
                continue
        else:
            text = path.read_text(encoding="utf-8").strip()
        if not text:
            continue
        doc_id = path.stem if stem_counts[path.stem] == 1 else f"{path.stem}{path.suffix.lower()}"
        title = path.stem.replace("_", " ").replace("-", " ")
        documents.append(Document(doc_id=doc_id, title=title, text=text, source=str(path)))

    if not documents:
        raise ValueError(f"No supported documents found in {data_dir} (.txt/.md/.pdf)")
    return documents


def corpus_fingerprint(data_dir: str | Path) -> str:
    """SHA-256 over the names and bytes of every file :func:`load_documents` reads.

    Stored in the index manifest so an index built from a different corpus
    (a file added, edited or removed) is detected and rebuilt instead of
    silently answering from stale chunks.
    """
    data_dir = Path(data_dir)
    digest = hashlib.sha256()
    if data_dir.exists():
        for path in sorted(data_dir.iterdir()):
            if not path.is_file() or path.suffix.lower() not in SUPPORTED_EXTENSIONS:
                continue
            digest.update(path.name.encode("utf-8") + b"\0")
            digest.update(hashlib.sha256(path.read_bytes()).digest())
    return digest.hexdigest()
