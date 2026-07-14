from __future__ import annotations

import sys
from importlib import metadata
from pathlib import Path

if sys.version_info >= (3, 11):
    import tomllib
else:
    import tomli as tomllib

import j_rlvr

REPO_ROOT = Path(__file__).resolve().parent.parent.parent


def test_pyproject_parses():
    with open(REPO_ROOT / "pyproject.toml", "rb") as f:
        data = tomllib.load(f)
    assert data["project"]["name"] == "j-rlvr"


def test_package_version_accessible():
    assert j_rlvr.__version__ == "0.1.0"


def test_installed_metadata_matches_when_installed():
    try:
        installed_version = metadata.version("j-rlvr")
    except metadata.PackageNotFoundError:
        return  # not installed (e.g. running tests without `pip install -e .`) -- OK
    assert installed_version == j_rlvr.__version__
