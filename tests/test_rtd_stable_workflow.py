from __future__ import annotations

import importlib.util
import io
import os
import subprocess
import sys
from pathlib import Path

import pytest


ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / ".github" / "scripts" / "update_rtd_stable.py"
WORKFLOW = ROOT / ".github" / "workflows" / "publish.yml"
OVERLAY_FILES = (
    "docs/conf.py",
    "docs/_static/css/nmr.css",
    "docs/_static/js/nmr-version-switcher.js",
    "docs/_templates/layout.html",
    "docs/_templates/nmr-version-switcher.html",
)


def _git(cwd: Path, *args: str, check: bool = True) -> str:
    result = subprocess.run(
        ["git", *args],
        cwd=cwd,
        check=check,
        capture_output=True,
        text=True,
    )
    return result.stdout.strip()


def _write_release(cwd: Path, version: str, *, selector: bool) -> None:
    (cwd / "pyproject.toml").write_text(
        f'[project]\nname = "spectrochempy-nmr"\nversion = "{version}"\n',
        encoding="utf-8",
    )
    source = cwd / "src" / "spectrochempy_nmr" / "__init__.py"
    source.parent.mkdir(parents=True, exist_ok=True)
    source.write_text(
        f'class NMRPlugin:\n    version = "{version}"\n', encoding="utf-8"
    )
    for path in OVERLAY_FILES:
        target = cwd / path
        target.parent.mkdir(parents=True, exist_ok=True)
        if not selector:
            target.unlink(missing_ok=True)
            continue
        if path.endswith("nmr-version-switcher.html"):
            text = '<div class="nmr-version-switcher"></div>\n'
        elif path.endswith("nmr-version-switcher.js"):
            text = '"readthedocs-addons-data-ready"\n'
        elif path.endswith("conf.py"):
            text = '"navbar-logo", "nmr-version-switcher"\n'
        else:
            text = "selector overlay\n"
        target.write_text(text, encoding="utf-8")


def _commit_and_tag(cwd: Path, version: str, *, selector: bool) -> str:
    _write_release(cwd, version, selector=selector)
    _git(cwd, "add", "-A")
    _git(cwd, "commit", "-m", f"release {version}")
    tag = f"spectrochempy-nmr-v{version}"
    _git(cwd, "tag", "-a", tag, "-m", tag)
    _git(cwd, "push", "origin", "master", "--tags")
    return tag


def _run_sync(
    cwd: Path, tag: str, *, published: str | None = None
) -> subprocess.CompletedProcess[str]:
    env = os.environ.copy()
    env.update(
        {
            "GIT_AUTHOR_NAME": "Test Agent",
            "GIT_AUTHOR_EMAIL": "test@example.invalid",
            "GIT_COMMITTER_NAME": "Test Agent",
            "GIT_COMMITTER_EMAIL": "test@example.invalid",
        }
    )
    return subprocess.run(
        [
            sys.executable,
            "-c",
            "import runpy, sys; "
            "module = runpy.run_path(sys.argv[1]); "
            "main = module['main']; "
            "main.__globals__['_latest_published_version'] = lambda: sys.argv[3]; "
            "sys.exit(main(['--release-tag', sys.argv[2]]))",
            str(SCRIPT),
            tag,
            published or tag.removeprefix("spectrochempy-nmr-v"),
        ],
        cwd=cwd,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )


def _load_updater():
    spec = importlib.util.spec_from_file_location("update_rtd_stable", SCRIPT)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def release_repository(tmp_path: Path) -> Path:
    origin = tmp_path / "origin.git"
    repo = tmp_path / "repo"
    _git(tmp_path, "init", "--bare", "--initial-branch=master", str(origin))
    repo.mkdir()
    _git(repo, "init", "--initial-branch=master")
    _git(repo, "config", "user.name", "Test Agent")
    _git(repo, "config", "user.email", "test@example.invalid")
    _git(repo, "remote", "add", "origin", str(origin))
    _commit_and_tag(repo, "0.7.0", selector=False)

    # The selector reaches master after the v0.7.0 package tag, so bootstrap
    # must overlay only the docs integration while preserving release sources.
    _write_release(repo, "0.7.0", selector=True)
    _git(repo, "add", "-A")
    _git(repo, "commit", "-m", "add selector to development docs")
    _git(repo, "push", "origin", "master")
    return repo


def test_bootstrap_seeds_stable_with_docs_overlay_only(
    release_repository: Path, monkeypatch: pytest.MonkeyPatch
):
    repo = release_repository
    tag_commit = _git(repo, "rev-parse", "spectrochempy-nmr-v0.7.0^{commit}")
    updater = _load_updater()
    monkeypatch.chdir(repo)
    monkeypatch.setattr(updater, "_latest_published_version", lambda: "0.7.0")

    updater.update_stable("spectrochempy-nmr-v0.7.0", manual_bootstrap=True)

    stable = _git(repo, "ls-remote", "origin", "refs/heads/stable").split()[0]
    assert _git(repo, "show", f"{stable}:src/spectrochempy_nmr/__init__.py").endswith(
        'version = "0.7.0"'
    )
    assert '"navbar-logo", "nmr-version-switcher"' in _git(
        repo, "show", f"{stable}:docs/conf.py"
    )
    changed = set(_git(repo, "diff", "--name-only", tag_commit, stable).splitlines())
    assert changed == set(OVERLAY_FILES)


def test_manual_bootstrap_rejects_a_tag_older_than_pypi_latest(
    release_repository: Path, monkeypatch: pytest.MonkeyPatch
):
    repo = release_repository
    updater = _load_updater()
    monkeypatch.chdir(repo)
    monkeypatch.setattr(updater, "_latest_published_version", lambda: "0.8.0")

    with pytest.raises(updater.StableUpdateError, match="latest final PyPI release"):
        updater.update_stable("spectrochempy-nmr-v0.7.0", manual_bootstrap=True)

    assert not _git(repo, "ls-remote", "origin", "refs/heads/stable")


def test_pypi_latest_ignores_prereleases_and_yanked_files(
    monkeypatch: pytest.MonkeyPatch,
):
    updater = _load_updater()
    payload = io.BytesIO(
        b'{"releases": {"0.6.0": [{"yanked": false}], '
        b'"0.7.0": [{"yanked": false}], '
        b'"0.8.0rc1": [{"yanked": false}], '
        b'"0.8.0": [{"yanked": true}]}}'
    )
    monkeypatch.setattr(updater, "urlopen", lambda *_args, **_kwargs: payload)

    assert updater._latest_published_version() == "0.7.0"


def test_automatic_run_cannot_advance_to_a_release_older_than_pypi_latest(
    release_repository: Path,
):
    repo = release_repository
    assert _run_sync(repo, "spectrochempy-nmr-v0.7.0").returncode == 0
    stable_before = _git(repo, "ls-remote", "origin", "refs/heads/stable")
    _git(repo, "checkout", "master")
    _commit_and_tag(repo, "0.8.0", selector=True)

    stale = _run_sync(repo, "spectrochempy-nmr-v0.8.0", published="0.9.0")

    assert stale.returncode == 1
    assert "latest final PyPI release (0.9.0)" in stale.stderr
    assert _git(repo, "ls-remote", "origin", "refs/heads/stable") == stable_before


def test_final_release_advances_stable_and_retries_are_idempotent(
    release_repository: Path,
):
    repo = release_repository
    bootstrap = _run_sync(repo, "spectrochempy-nmr-v0.7.0")
    assert bootstrap.returncode == 0, bootstrap.stderr

    _git(repo, "checkout", "master")
    tag = _commit_and_tag(repo, "0.8.0", selector=True)
    release_sha = _git(repo, "rev-parse", f"{tag}^{{commit}}")

    result = _run_sync(repo, tag)
    assert result.returncode == 0, result.stderr
    assert (
        _git(repo, "ls-remote", "origin", "refs/heads/stable").split()[0] == release_sha
    )

    retry = _run_sync(repo, tag)
    assert retry.returncode == 0, retry.stderr
    assert "no update needed" in retry.stdout
    assert (
        _git(repo, "ls-remote", "origin", "refs/heads/stable").split()[0] == release_sha
    )


def test_older_release_cannot_rewind_stable(release_repository: Path):
    repo = release_repository
    assert _run_sync(repo, "spectrochempy-nmr-v0.7.0").returncode == 0
    _git(repo, "checkout", "master")
    _commit_and_tag(repo, "0.8.0", selector=True)
    assert _run_sync(repo, "spectrochempy-nmr-v0.8.0").returncode == 0
    stable_before = _git(repo, "ls-remote", "origin", "refs/heads/stable").split()[0]

    stale = _run_sync(repo, "spectrochempy-nmr-v0.7.0")

    assert stale.returncode == 1
    assert "older than RTD stable" in stale.stderr
    assert (
        _git(repo, "ls-remote", "origin", "refs/heads/stable").split()[0]
        == stable_before
    )


@pytest.mark.parametrize(
    "tag", ["spectrochempy-nmr-v0.8.0rc1", "spectrochempy-v0.8.0", "v0.8.0"]
)
def test_non_final_or_foreign_tags_are_rejected(release_repository: Path, tag: str):
    result = _run_sync(release_repository, tag)
    assert result.returncode == 1
    assert "final NMR release tag" in result.stderr


def test_workflow_only_updates_stable_after_final_pypi_release_or_explicit_bootstrap():
    workflow = WORKFLOW.read_text(encoding="utf-8")
    assert "needs: [build, publish-pypi]" in workflow
    assert "github.event.release.prerelease == false" in workflow
    assert "github.repository == 'spectrochempy/spectrochempy_nmr'" in workflow
    assert "needs.publish-pypi.result == 'success'" in workflow
    assert "inputs.update_docs_stable == true" in workflow
    assert "--manual-bootstrap" in workflow
    assert "github.ref == 'refs/heads/master'" in workflow
    assert "github.event_name == 'release'" in workflow
    assert "contents: read" in workflow
    assert "token: ${{ secrets.RTD_STABLE_PUSH_TOKEN }}" in workflow
    assert "Require dedicated stable branch credentials" in workflow
    assert "Contents and Workflows write permissions" in workflow
    assert "update_rtd_stable.py" in workflow
