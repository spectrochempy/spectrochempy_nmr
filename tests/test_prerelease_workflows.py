"""Publication contracts exercised without credentials or service mutations."""

import hashlib
import importlib
import io
import json
import os
import shlex
import subprocess
import sys
import tarfile
import tomllib
import zipfile
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace

import pytest
import yaml
import zstandard
from test_rtd_stable_workflow import _commit_and_tag, _git
from test_rtd_stable_workflow import release_repository  # noqa: F401 - pytest fixture

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / ".github/scripts"))
policy = importlib.import_module("release_contract")
conda = importlib.import_module("publish_conda")
docs = importlib.import_module("publish_prerelease_docs")


def event(version="0.8.0rc1"):
    return {
        "action": "published",
        "release": {
            "id": 123,
            "tag_name": policy.PREFIX + version,
            "draft": False,
            "prerelease": "rc" in version,
            "published_at": "2026-12-09T12:00:00Z",
        },
    }


@pytest.mark.parametrize(
    "version,label",
    [
        ("0.8.0rc1", "prerelease"),
        ("0.8.0rc2", "prerelease"),
        ("0.8.0rc3", "prerelease"),
        ("0.8.0rc4", "prerelease"),
        ("0.8.0", "main"),
    ],
)
def test_canonical_published_routes(version, label):
    payload = event(version)
    assert policy.published(payload, payload["release"])["label"] == label


@pytest.mark.parametrize(
    "nmr,core",
    [
        ("0.8.0rc1", "1.5.0rc1"),
        ("0.8.0rc2", "1.5.0rc2"),
        ("0.8.0rc3", "1.5.0rc2"),
        ("0.8.0rc4", "1.5.0rc3"),
        ("0.8.0", "1.5.0"),
        ("0.8.1", "1.5.1"),
    ],
)
def test_candidate_core_pairs_preserve_published_rc1(nmr, core):
    assert policy.describe(nmr)["core"] == core


@pytest.mark.parametrize(
    "version",
    [
        "00.8.0rc1",
        "0.8.0rc01",
        "0.8.0rc0",
        "0.8.0.dev1",
        "0.8.0b1",
        "0.8",
        "plugin-v0.8.0",
    ],
)
def test_unsupported_versions_never_route(version):
    with pytest.raises(ValueError):
        policy.describe(version)


@pytest.mark.parametrize(
    "field,value",
    [("draft", True), ("prerelease", False), ("prerelease", 1), ("published_at", None)],
)
def test_unpublished_or_misclassified_candidate_is_rejected(field, value):
    payload = event()
    payload["release"][field] = value
    with pytest.raises(ValueError):
        policy.published(payload)


def test_live_release_identity_cannot_change():
    payload = event()
    live = deepcopy(payload["release"])
    live["id"] = 124
    with pytest.raises(ValueError, match="identity"):
        policy.published(payload, live)


def test_candidate_metadata_and_ci_are_consistent():
    project = tomllib.loads((ROOT / "pyproject.toml").read_text())
    recipe = yaml.safe_load((ROOT / "recipe.yaml").read_text())
    assert "version" in project["project"]["dynamic"]
    assert "version" not in project["project"]
    assert recipe["context"]["version"] == "0.8.1"
    assert "spectrochempy>=1.1.0,<2" in project["project"]["dependencies"]
    ci = yaml.safe_load((ROOT / ".github/workflows/test.yml").read_text())
    candidate = ci["jobs"]["candidate-core"]
    assert candidate["strategy"]["matrix"]["core-version"] == [
        "1.5.0rc1",
        "1.5.0rc2",
        "1.5.0rc3",
        "1.5.1",
    ]
    commands = "\n".join(step.get("run", "") for step in candidate["steps"])
    assert '"spectrochempy==${{ matrix.core-version }}" dist/*.whl' in commands
    assert '"spectrochempy==${{ matrix.core-version }}" dist/*.tar.gz' in commands
    assert "tests/test_pulsar_fitting.py" in commands
    assert "assert scp.nmr.CentralTransitionModel" in commands


@pytest.fixture(params=["conda", "tar.bz2"])
def artifact(tmp_path, request):
    path = tmp_path / f"spectrochempy-nmr-0.8.0rc1-0_noarch.{request.param}"
    data = json.dumps(
        {"name": "spectrochempy-nmr", "version": "0.8.0rc1", "subdir": "noarch"}
    ).encode()
    info = io.BytesIO()
    with tarfile.open(fileobj=info, mode="w") as archive:
        member = tarfile.TarInfo("info/index.json")
        member.size = len(data)
        archive.addfile(member, io.BytesIO(data))
    if request.param == "conda":
        with zipfile.ZipFile(path, "w") as archive:
            archive.writestr(
                "info-package.tar.zst",
                zstandard.ZstdCompressor().compress(info.getvalue()),
            )
    else:
        import bz2

        path.write_bytes(bz2.compress(info.getvalue()))
    return path


def row(path):
    return {
        "version": "0.8.0rc1",
        "basename": f"noarch/{path.name}",
        "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "labels": ["prerelease"],
    }


def test_identical_conda_artifact_is_not_uploaded(artifact, monkeypatch):
    monkeypatch.setattr(
        conda,
        "urlopen",
        lambda *a, **k: io.BytesIO(json.dumps([row(artifact)]).encode()),
    )
    monkeypatch.setattr(
        conda.subprocess, "run", lambda *a, **k: pytest.fail("must not upload")
    )
    conda.upload(event(), event()["release"], artifact)


@pytest.mark.parametrize(
    "field,value",
    [("labels", ["main"]), ("sha256", "wrong"), ("basename", "noarch/different.conda")],
)
def test_conda_conflicts_never_overwrite(artifact, monkeypatch, field, value):
    record = row(artifact)
    record[field] = value
    monkeypatch.setattr(
        conda, "urlopen", lambda *a, **k: io.BytesIO(json.dumps([record]).encode())
    )
    with pytest.raises(ValueError, match="overwrite"):
        conda.upload(event(), event()["release"], artifact)


def test_conda_embedded_metadata_is_checked_before_network(artifact, monkeypatch):
    monkeypatch.setattr(
        conda,
        "index",
        lambda path: {
            "name": "spectrochempy-nmr",
            "version": "0.7.0",
            "subdir": "noarch",
        },
    )
    monkeypatch.setattr(
        conda, "urlopen", lambda *a, **k: pytest.fail("must not contact registry")
    )
    with pytest.raises(ValueError, match="metadata"):
        conda.upload(event(), event()["release"], artifact)


def test_conda_upload_routes_to_prerelease_without_force(artifact, monkeypatch):
    states = iter([False, True])
    monkeypatch.setattr(conda, "remote_state", lambda *a: next(states))
    monkeypatch.setenv("ANACONDA_API_TOKEN", "test-token")
    calls = []
    monkeypatch.setattr(
        conda.subprocess,
        "run",
        lambda args, **k: calls.append(args) or SimpleNamespace(returncode=0),
    )
    conda.upload(event(), event()["release"], artifact, delay=0)
    assert calls[0][-3:] == ["--label", "prerelease", str(artifact)]
    assert "--force" not in calls[0]
    with pytest.raises(ValueError, match="label"):
        conda.upload(event(), event()["release"], artifact, requested_label="main")


class Client:
    def __init__(self):
        self.calls = []
        self.items = {
            "latest": {"type": "branch", "identifier": "master"},
            "stable": {"type": "branch", "verbose_name": "stable", "ref": None},
            "prerelease": {"type": "branch", "verbose_name": "prerelease", "ref": None},
        }

    def versions(self):
        return self.items

    def request(self, method, path, data=None):
        self.calls.append((method, path, data))
        if path.endswith("/builds/"):
            return {"build": {"id": 321}, "version": {"slug": "prerelease"}}
        return {"default_version": "latest"}


@pytest.fixture
def candidate_repo(request, monkeypatch):
    repo = request.getfixturevalue("release_repository")
    monkeypatch.chdir(repo)
    monkeypatch.setattr(docs.git, "_latest_published_version", lambda: "0.7.0")
    docs.git.update_stable("spectrochempy-nmr-v0.7.0", manual_bootstrap=True)
    _commit_and_tag(repo, "0.8.0rc1", selector=True)
    return repo


def test_rtd_candidate_advances_only_prerelease_and_retries_safely(candidate_repo):
    stable = _git(candidate_repo, "ls-remote", "origin", "refs/heads/stable").split()[0]
    client = Client()
    plan = docs.publish(event(), event()["release"], client=client, apply=True, delay=0)
    assert plan["build"] == 321
    assert _git(candidate_repo, "ls-remote", "origin", "refs/heads/stable").startswith(
        stable
    )
    assert _git(
        candidate_repo, "ls-remote", "origin", "refs/heads/prerelease"
    ).startswith(plan["commit"])
    assert (
        "PATCH",
        "versions/prerelease/",
        {"active": True, "hidden": False},
    ) in client.calls
    assert not any("versions/stable/" in path for _, path, _ in client.calls)
    assert (
        docs.publish(event(), event()["release"], client=client, apply=True, delay=0)[
            "previous"
        ]
        == plan["commit"]
    )
    _commit_and_tag(candidate_repo, "0.8.0rc2", selector=True)
    data = event("0.8.0rc2")
    docs.publish(data, data["release"], client=client, apply=True, delay=0)
    client.calls.clear()
    assert docs.publish(event(), event()["release"], client=client, apply=True) is None
    assert client.calls == []


def test_rtd_incorrect_mapping_never_creates_branch(candidate_repo):
    client = Client()
    client.items["latest"]["identifier"] = "wrong"
    with pytest.raises(ValueError, match="master"):
        docs.publish(event(), event()["release"], client=client, apply=True)
    assert not _git(candidate_repo, "ls-remote", "origin", "refs/heads/prerelease")


def test_rtd_requires_credentials_and_confirms_build(candidate_repo):
    with pytest.raises(ValueError, match="credentials"):
        docs.publish(event(), event()["release"], apply=True)
    assert not _git(candidate_repo, "ls-remote", "origin", "refs/heads/prerelease")
    client = Client()
    client.request = lambda *a, **k: {"default_version": "latest"}
    with pytest.raises(RuntimeError, match="confirm"):
        docs.publish(event(), event()["release"], client=client, apply=True)


def test_rtd_lease_rejects_a_concurrent_candidate(candidate_repo, monkeypatch):
    original = docs.git._git

    def racing(*args, **kwargs):
        if args[0] == "push":
            _git(candidate_repo, "commit", "--allow-empty", "-m", "concurrent")
            _git(candidate_repo, "push", "origin", "HEAD:refs/heads/prerelease")
        return original(*args, **kwargs)

    monkeypatch.setattr(docs.git, "_git", racing)
    with pytest.raises(docs.git.StableUpdateError):
        docs.publish(event(), event()["release"], client=Client(), apply=True)


def test_rtd_api_client_refuses_external_urls():
    client = docs.Client("must-not-leak")
    with pytest.raises(ValueError, match="leaves"):
        client.request("GET", "https://example.com/")


def test_workflows_only_expose_candidate_docs_after_publication():
    workflow = yaml.safe_load((ROOT / ".github/workflows/publish.yml").read_text())
    job = workflow["jobs"]["update-rtd-prerelease"]
    assert "github.event.action == 'published'" in job["if"]
    assert "github.event.release.prerelease == true" in job["if"]
    assert "publish-pypi" in job["needs"]
    assert (
        "github.event.release.prerelease == false"
        in workflow["jobs"]["update-rtd-stable"]["if"]
    )


@pytest.mark.parametrize("candidate", ["0.8.0rc1", "0.8.0rc2", "0.8.0rc3", "0.8.0rc4"])
def test_prerelease_docs_context_uses_exact_candidate_and_banner(
    monkeypatch, candidate
):
    monkeypatch.setenv("READTHEDOCS_VERSION", "prerelease")
    monkeypatch.setenv("READTHEDOCS_GIT_IDENTIFIER", "prerelease")
    monkeypatch.setenv("READTHEDOCS_GIT_COMMIT_HASH", "a" * 40)
    code = (
        "import json,runpy,sys,spectrochempy_nmr; "
        f"spectrochempy_nmr.NMRPlugin.version={candidate!r}; "
        "c=runpy.run_path(sys.argv[1]); "
        "print(json.dumps({k:c[k] for k in "
        "['release','github_ref','core_docs_url','html_theme_options','html_context']}))"
    )
    output = subprocess.check_output(
        [sys.executable, "-I", "-c", code, str(ROOT / "docs/conf.py")], text=True
    )
    conf = json.loads(output.splitlines()[-1])
    assert conf["release"] == candidate
    assert conf["github_ref"] == "a" * 40
    assert conf["core_docs_url"].endswith("/prerelease")
    assert (
        "Release-candidate documentation" in conf["html_theme_options"]["announcement"]
    )
    assert conf["html_context"]["nmr_docs_noindex"] is True


def test_first_rtd_registration_can_arrive_after_initial_poll(candidate_repo):
    client = Client()
    complete = client.items.copy()
    client.items.pop("prerelease")
    attempts = []

    def versions():
        attempts.append(1)
        return complete if len(attempts) >= 4 else client.items

    client.versions = versions
    plan = docs.publish(event(), event()["release"], client=client, apply=True, delay=0)
    assert plan["build"] == 321
    assert len(attempts) >= 4


def test_candidate_cannot_revive_after_final_docs(candidate_repo):
    _commit_and_tag(candidate_repo, "0.8.0", selector=True)
    final = _git(candidate_repo, "rev-parse", "spectrochempy-nmr-v0.8.0^{commit}")
    _git(candidate_repo, "push", "--force", "origin", f"{final}:refs/heads/stable")
    client = Client()
    assert docs.publish(event(), event()["release"], client=client, apply=True) is None
    assert client.calls == []
    assert not _git(candidate_repo, "ls-remote", "origin", "refs/heads/prerelease")


@pytest.mark.parametrize(
    "version", ["0.8.0rc2.dev5", "0.8.1.dev0", "0.8.0rc1", "0.8.0"]
)
def test_manual_build_policy_preserves_artifact_version(version):
    assert policy.describe_build(version)["version"] == version
    if ".dev" in version:
        assert policy.describe_build(version) == {
            "version": version,
            "core": "1.5.0rc3",
        }
        with pytest.raises(ValueError):
            policy.published(event(version))


@pytest.mark.parametrize("event_name", ["workflow_dispatch", "release"])
def test_workflow_policy_distinguishes_development_builds(tmp_path, event_name):
    workflow = yaml.safe_load((ROOT / ".github/workflows/publish.yml").read_text())
    command = next(
        step["run"]
        for step in workflow["jobs"]["build"]["steps"]
        if step.get("id") == "policy"
    )
    python = tmp_path / "python"
    python.write_text(
        '#!/bin/sh\nif [ "$1" = "-m" ] && [ "$2" = "setuptools_scm" ]; then\n'
        '  echo "0.8.0rc2.dev5"\nelse\n'
        f'  exec {shlex.quote(sys.executable)} "$@"\nfi\n'
    )
    python.chmod(0o755)
    output = tmp_path / "outputs"
    env = os.environ | {
        "PATH": str(tmp_path) + os.pathsep + os.environ["PATH"],
        "GITHUB_EVENT_NAME": event_name,
        "GITHUB_OUTPUT": str(output),
    }
    result = subprocess.run(
        ["bash", "-euo", "pipefail", "-c", command],
        cwd=ROOT,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    if event_name == "workflow_dispatch":
        assert result.returncode == 0, result.stderr
        assert "version=0.8.0rc2.dev5" in output.read_text()
        assert "core=1.5.0rc3" in output.read_text()
    else:
        assert result.returncode != 0


def test_prerelease_can_follow_scm_versioned_stable(candidate_repo, monkeypatch):
    repo = candidate_repo
    for path in ("pyproject.toml", "src/spectrochempy_nmr/__init__.py"):
        (repo / path).write_text((ROOT / path).read_text())
    _git(repo, "add", ".")
    _git(repo, "commit", "-m", "SCM final release")
    _git(repo, "tag", "spectrochempy-nmr-v0.8.0")
    stable = _git(repo, "rev-parse", "HEAD")
    _git(repo, "push", "origin", "master", "--tags")
    monkeypatch.setattr(docs.git, "_latest_published_version", lambda: "0.8.0")
    assert docs.git.update_stable("spectrochempy-nmr-v0.8.0") == stable
    _git(repo, "commit", "--allow-empty", "-m", "SCM candidate release")
    _git(repo, "tag", "spectrochempy-nmr-v0.9.0rc1")
    _git(repo, "push", "origin", "master", "--tags")
    plan = docs.branch_plan(policy.describe("0.9.0rc1"))
    assert plan["commit"] == _git(repo, "rev-parse", "HEAD")
