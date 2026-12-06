"""Text cleaning: lowercase, strip URLs / digits / punctuation, drop NLTK
stop words, WordNet-lemmatize what is left.

The NLTK data (stopwords + wordnet) is fetched lazily on first use —
importing this module must never hit the network.
"""
from __future__ import annotations

import re
import string

_lemmatizer = None
_stop_words: set[str] | None = None
_CORPORA = ("stopwords", "wordnet")


def corpus_installed(name: str) -> bool:
    """True when an NLTK corpus is installed, extracted *or* as its zip.

    ``nltk.download("wordnet")`` leaves ``corpora/wordnet.zip`` in place, and
    ``nltk.data.find("corpora/wordnet")`` does not see the zip — probing only
    the directory form re-contacted the NLTK index on every cold start.
    """
    import nltk

    for resource in (f"corpora/{name}", f"corpora/{name}.zip"):
        try:
            nltk.data.find(resource)
            return True
        except LookupError:
            continue
    return False


def ensure_nltk() -> None:
    """Download the two small NLTK datasets once, quietly and idempotently."""
    global _lemmatizer, _stop_words
    if _lemmatizer is not None:
        return
    import nltk
    from nltk.corpus import stopwords
    from nltk.stem import WordNetLemmatizer

    for pkg in _CORPORA:
        if not corpus_installed(pkg):
            nltk.download(pkg, quiet=True)
    _lemmatizer = WordNetLemmatizer()
    _stop_words = set(stopwords.words("english"))


def clean_text(text: str) -> str:
    """Lowercase, strip URLs / digits / punctuation, drop stop words,
    lemmatize — the exact sequence the original script used."""
    ensure_nltk()
    assert _lemmatizer is not None and _stop_words is not None  # for type checkers
    text = text.lower()
    text = re.sub(r"http\S+", "", text)
    text = re.sub(r"\d+", "", text)
    text = text.translate(str.maketrans("", "", string.punctuation))
    words = [ _lemmatizer.lemmatize(w) for w in text.split() if w not in _stop_words ]
    return " ".join(words)
