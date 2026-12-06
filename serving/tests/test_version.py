"""Release metadata stays consistent: one version everywhere, live security.txt."""
from __future__ import annotations

import re
from datetime import datetime, timedelta, timezone
from pathlib import Path

from fastapi.testclient import TestClient

from serving.app import __version__
from serving.app.main import create_app

REPO = Path(__file__).resolve().parents[2]


def test_api_version_matches_citation_and_changelog():
    # the API reported 2.6.0 through v2.13.0 — nothing tied it to releases
    citation = (REPO / "CITATION.cff").read_text(encoding="utf-8")
    assert re.search(r"^version:\s*v?(\S+)", citation, re.M).group(1) == __version__
    changelog = (REPO / "CHANGELOG.md").read_text(encoding="utf-8")
    assert re.search(rf"^## \[{re.escape(__version__)}\]", changelog, re.M)


def test_compose_image_tags_match_the_version():
    compose = (REPO / "docker-compose.yml").read_text(encoding="utf-8")
    tags = re.findall(r"image:\s*ml-portfolio-[a-z]+:(\S+)", compose)
    assert tags and set(tags) == {__version__}


def _fields(text: str) -> dict[str, str]:
    return dict(line.split(": ", 1) for line in text.splitlines() if ": " in line)


def test_landing_and_api_security_txt_agree_and_are_not_about_to_expire(fake_registry):
    api = _fields(TestClient(create_app(registry=fake_registry)).get("/.well-known/security.txt").text)
    landing = _fields((REPO / "landing" / ".well-known" / "security.txt").read_text(encoding="utf-8"))
    for field in ("Contact", "Expires", "Preferred-Languages", "Policy"):
        assert api[field] == landing[field], field
    expires = datetime.fromisoformat(api["Expires"].replace("Z", "+00:00"))
    # RFC 9116: Expires must stay in the future; renew a month ahead.
    assert expires - datetime.now(timezone.utc) > timedelta(days=30), "renew security.txt Expires"
