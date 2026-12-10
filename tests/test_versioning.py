"""Exercise NMR tag selection and development versions in an isolated Git repo."""

import shutil
import subprocess
import sys
from pathlib import Path

import pytest
import yaml

from test_rtd_stable_workflow import _git, _load_updater
from test_rtd_stable_workflow import release_repository  # noqa: F401 - pytest fixture

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def version_repo(tmp_path):
    pytest.importorskip("setuptools_scm")
    shutil.copyfile(ROOT / "pyproject.toml", tmp_path / "pyproject.toml")
    (tmp_path / "docs").mkdir()
    (tmp_path / "docs/conf.py").write_text('project = "NMR version test"\n')
    _git(tmp_path, "init", "--initial-branch=master")
    _git(tmp_path, "config", "user.name", "Version Test")
    _git(tmp_path, "config", "user.email", "test@example.invalid")
    _git(tmp_path, "add", ".")
    _git(tmp_path, "commit", "-m", "initial")
    _git(tmp_path, "tag", "spectrochempy-nmr-v0.8.0rc1")
    return tmp_path


def scm_version(repo):
    return subprocess.check_output(
        [sys.executable, "-m", "setuptools_scm"], cwd=repo, text=True
    ).strip()


def test_exact_tag_development_distance_and_dirty_state(version_repo):
    repo = version_repo
    assert scm_version(repo) == "0.8.0rc1"
    for _ in range(5):
        _git(repo, "commit", "--allow-empty", "-m", "development")
    # Tags from another product must never change the NMR version.
    _git(repo, "tag", "spectrochempy-v9.0.0")
    assert scm_version(repo) == "0.8.0rc2.dev5"
    with (repo / "pyproject.toml").open("a") as stream:
        stream.write("\n# local edit\n")
    assert scm_version(repo) == "0.8.0rc2.dev5+dirty"


def test_release_docs_read_dynamic_versions(version_repo, monkeypatch):
    repo = version_repo
    updater = _load_updater()
    monkeypatch.chdir(repo)
    assert updater._version_at("HEAD") == "0.8.0rc1"
    _git(repo, "commit", "--allow-empty", "-m", "development")
    with pytest.raises(updater.StableUpdateError):
        updater._version_at("HEAD")
    _git(repo, "tag", "spectrochempy-nmr-v0.8.0rc2")
    assert updater._version_at("HEAD") == "0.8.0rc2"


def test_final_release_and_following_development(version_repo):
    repo = version_repo
    _git(repo, "commit", "--allow-empty", "-m", "final release")
    _git(repo, "tag", "spectrochempy-nmr-v0.8.0")
    assert scm_version(repo) == "0.8.0"
    _git(repo, "commit", "--allow-empty", "-m", "next development")
    assert scm_version(repo) == "0.8.1.dev1"


def test_dynamic_release_advances_legacy_stable(request):
    from test_rtd_stable_workflow import _run_sync

    repo = request.getfixturevalue("release_repository")
    assert _run_sync(repo, "spectrochempy-nmr-v0.7.0").returncode == 0
    _git(repo, "checkout", "master")
    shutil.copyfile(ROOT / "pyproject.toml", repo / "pyproject.toml")
    shutil.copyfile(
        ROOT / "src/spectrochempy_nmr/__init__.py",
        repo / "src/spectrochempy_nmr/__init__.py",
    )
    _git(repo, "add", ".")
    _git(repo, "commit", "-m", "automatic versioning")
    _git(repo, "tag", "spectrochempy-nmr-v0.8.0")
    _git(repo, "push", "origin", "master", "--tags")
    result = _run_sync(repo, "spectrochempy-nmr-v0.8.0")
    assert result.returncode == 0, result.stderr
    assert _git(repo, "ls-remote", "origin", "refs/heads/stable").split()[0] == _git(
        repo, "rev-parse", "spectrochempy-nmr-v0.8.0"
    )


@pytest.mark.parametrize("distance", [0, 5])
def test_rtd_hooks_restore_version_in_tagless_shallow_clone(version_repo, distance):
    repo = version_repo
    for _ in range(distance):
        _git(repo, "commit", "--allow-empty", "-m", "development")
    clone = repo.with_name(repo.name + "-rtd-checkout")
    _git(repo.parent, "clone", "--depth", "1", "--no-tags", repo.as_uri(), str(clone))
    assert _git(clone, "rev-parse", "--is-shallow-repository") == "true"
    assert not _git(clone, "tag", "--list")
    head = _git(clone, "rev-parse", "HEAD")
    jobs = yaml.safe_load((ROOT / ".readthedocs.yaml").read_text())["build"]["jobs"]
    for command in jobs["post_checkout"]:
        subprocess.run(["sh", "-eu", "-c", command], cwd=clone, check=True)
    assert _git(clone, "rev-parse", "--is-shallow-repository") == "false"
    assert _git(clone, "rev-parse", "HEAD") == head
    expected = "0.8.0rc1" if distance == 0 else "0.8.0rc2.dev5"
    assert scm_version(clone) == expected
    # A cached full checkout must work too.
    for command in jobs["post_checkout"]:
        subprocess.run(["sh", "-eu", "-c", command], cwd=clone, check=True)
    with (clone / "docs/conf.py").open("a") as stream:
        stream.write("\n# Sphinx configuration injected by RTD\n")
    assert scm_version(clone) != expected
    for command in jobs["pre_install"]:
        subprocess.run(["sh", "-eu", "-c", command], cwd=clone, check=True)
    assert scm_version(clone) == expected


def test_dynamic_bootstrap_keeps_tag_with_newer_master_docs(request):
    from test_rtd_stable_workflow import _run_sync

    repo = request.getfixturevalue("release_repository")
    shutil.copyfile(ROOT / "pyproject.toml", repo / "pyproject.toml")
    shutil.copyfile(
        ROOT / "src/spectrochempy_nmr/__init__.py",
        repo / "src/spectrochempy_nmr/__init__.py",
    )
    _git(repo, "add", ".")
    _git(repo, "commit", "-m", "SCM release")
    _git(repo, "tag", "spectrochempy-nmr-v0.8.0")
    release_sha = _git(repo, "rev-parse", "HEAD")
    (repo / "docs/_static/css/nmr.css").write_text("newer master styles\n")
    _git(repo, "add", ".")
    _git(repo, "commit", "-m", "newer documentation")
    _git(repo, "push", "origin", "master", "--tags")
    for _ in range(2):
        result = _run_sync(repo, "spectrochempy-nmr-v0.8.0")
        assert result.returncode == 0, result.stderr
        assert (
            _git(repo, "ls-remote", "origin", "refs/heads/stable").split()[0]
            == release_sha
        )
    _git(repo, "checkout", "--detach", release_sha)
    assert scm_version(repo) == "0.8.0"


@pytest.mark.parametrize(
    "workflow,job",
    [
        ("test.yml", "artifacts"),
        ("agilent-qualification.yml", "agilent-real"),
        ("publish.yml", "build"),
        ("publish_conda.yml", "build"),
    ],
)
def test_source_build_checkout_retains_nmr_version(version_repo, workflow, job):
    repo = version_repo
    for _ in range(5):
        _git(repo, "commit", "--allow-empty", "-m", "development")
    config = yaml.safe_load((ROOT / ".github/workflows" / workflow).read_text())
    checkout = next(
        step
        for step in config["jobs"][job]["steps"]
        if step.get("uses", "").startswith("actions/checkout@")
    )
    depth = checkout.get("with", {}).get("fetch-depth", 1)
    clone = repo.with_name(repo.name + "-workflow-checkout")
    args = ["clone"]
    if int(depth):
        args += ["--depth", str(depth)]
    _git(repo.parent, *args, repo.as_uri(), str(clone))
    assert scm_version(clone) == "0.8.0rc2.dev5"
