"""Deployment packaging contracts: every Dockerfile COPY source must exist.

The API image was unbuildable from the day it was added: the Dockerfiles
copied requirements-docker.txt but not the requirements.txt it includes
(``-r requirements.txt``), and the HF Space staging set shipped neither.
These tests parse the Dockerfiles so that class of drift fails in CI.
"""
from __future__ import annotations

import importlib.util
import re
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[2]


def _copy_sources(dockerfile: Path) -> list[str]:
    sources: list[str] = []
    for line in dockerfile.read_text(encoding="utf-8").splitlines():
        match = re.match(r"^COPY\s+(?!--from)(.+)$", line.strip())
        if match:
            parts = match.group(1).split()
            sources.extend(parts[:-1])  # last token is the destination
    return sources


def _staging_sources() -> set[str]:
    spec = importlib.util.spec_from_file_location("deploy_space", REPO / "scripts" / "deploy_serving_space.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return {dst for _, dst in module.COPY_SET}


@pytest.mark.parametrize("dockerfile", ["Dockerfile", "hf-space-serving/Dockerfile"])
def test_every_copy_source_exists_in_the_repo(dockerfile):
    missing = [src for src in _copy_sources(REPO / dockerfile) if not (REPO / src).exists()]
    assert missing == []


@pytest.mark.parametrize("dockerfile", ["Dockerfile", "hf-space-serving/Dockerfile"])
def test_requirement_includes_are_copied_too(dockerfile):
    copied = set(_copy_sources(REPO / dockerfile))
    for req in [s for s in copied if s.endswith(".txt")]:
        for line in (REPO / req).read_text(encoding="utf-8").splitlines():
            include = re.match(r"^-r\s+(\S+)", line.strip())
            if include:
                needed = (Path(req).parent / include.group(1)).as_posix()
                assert needed in copied, f"{req} includes {needed}, which is not copied"


def test_space_staging_covers_every_copy_source():
    staged = _staging_sources()
    sources = _copy_sources(REPO / "hf-space-serving" / "Dockerfile")
    missing = [s for s in sources if not any(s == d or s.startswith(d.rstrip("/") + "/") for d in staged)]
    assert missing == []
