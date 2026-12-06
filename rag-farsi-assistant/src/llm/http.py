"""HTTP plumbing shared by the LLM providers."""
from __future__ import annotations

import threading

import requests


class SessionPool:
    """One :class:`requests.Session` per thread.

    A Session keeps TCP/TLS connections alive between calls — every
    ``requests.post`` used to open (and handshake) a fresh connection to the
    provider. Sessions are not documented as thread-safe and the serving
    layer calls providers from a thread pool, so each thread gets its own.
    """

    def __init__(self) -> None:
        self._local = threading.local()

    def get(self) -> requests.Session:
        session = getattr(self._local, "session", None)
        if session is None:
            session = requests.Session()
            self._local.session = session
        return session
