"""Only latest and external docs install the matching development Core."""

import importlib.util
from pathlib import Path

import pytest

spec = importlib.util.spec_from_file_location(
    "install_development_core",
    Path(__file__).parents[1] / "docs/install_development_core.py",
)
installer = importlib.util.module_from_spec(spec)
spec.loader.exec_module(installer)


@pytest.mark.parametrize(
    "kind,version,install",
    [
        ("external", "219", True),
        ("branch", "latest", True),
        ("branch", "stable", False),
        ("branch", "prerelease", False),
        ("tag", "spectrochempy-nmr-v0.8.0rc1", False),
        ("tag", "latest", False),
        ("", "", False),
    ],
)
def test_runtime_selection_preserves_release_channels(
    monkeypatch, kind, version, install
):
    monkeypatch.setenv("READTHEDOCS_VERSION_TYPE", kind)
    monkeypatch.setenv("READTHEDOCS_VERSION", version)
    calls = []
    monkeypatch.setattr(
        installer.subprocess, "run", lambda command, **kw: calls.append((command, kw))
    )
    installer.main()
    assert len(calls) == (2 if install else 0)
    if install:
        assert calls[0][0][-1].endswith("requirements-core-development.txt")
        assert "--no-deps" in calls[0][0]
        assert calls[1][0][-2:] == ["pip", "check"]
        assert all(options["check"] for _, options in calls)
