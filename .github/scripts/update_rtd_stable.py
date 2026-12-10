#!/usr/bin/env python3
"""Advance the RTD ``stable`` branch to a final NMR release safely."""

from __future__ import annotations

import argparse
import ast
import json
import re
import subprocess
import sys
import tomllib
from pathlib import Path
from urllib.request import urlopen

RELEASE_TAG = re.compile(r"^spectrochempy-nmr-v(?P<version>\d+\.\d+\.\d+)$")
VERSION = re.compile(r"^(?P<major>\d+)\.(?P<minor>\d+)\.(?P<patch>\d+)$")
PLUGIN_SOURCE = "src/spectrochempy_nmr/__init__.py"
OVERLAY_FILES = (
    "docs/conf.py",
    "docs/_static/css/nmr.css",
    "docs/_static/js/nmr-version-switcher.js",
    "docs/_templates/layout.html",
    "docs/_templates/nmr-version-switcher.html",
)
BOT_NAME = "github-actions[bot]"
BOT_EMAIL = "41898282+github-actions[bot]@users.noreply.github.com"


class StableUpdateError(RuntimeError):
    """Raised when a stable update fails a release safety check."""


def _git(*args: str, check: bool = True) -> str:
    result = subprocess.run(
        ["git", *args],
        check=False,
        capture_output=True,
        text=True,
    )
    if check and result.returncode:
        raise StableUpdateError(result.stderr.strip() or result.stdout.strip())
    if result.returncode:
        return ""
    return result.stdout.strip()


def _has_object(object_name: str) -> bool:
    result = subprocess.run(
        ["git", "cat-file", "-e", object_name],
        check=False,
        capture_output=True,
        text=True,
    )
    return result.returncode == 0


def _version_tuple(value: str) -> tuple[int, int, int]:
    match = VERSION.fullmatch(value)
    if match is None:
        raise StableUpdateError(f"Expected a final X.Y.Z version, got {value!r}.")
    return tuple(int(match.group(name)) for name in ("major", "minor", "patch"))


def _release_tag_version(tag: str) -> str:
    match = RELEASE_TAG.fullmatch(tag)
    if match is None:
        raise StableUpdateError(
            f"Expected a final NMR release tag like "
            f"'spectrochempy-nmr-v0.7.0', got {tag!r}."
        )
    return match.group("version")


def _latest_published_version() -> str:
    """Return the latest non-yanked final NMR release listed on PyPI."""
    url = "https://pypi.org/pypi/spectrochempy-nmr/json"
    try:
        with urlopen(url, timeout=20) as response:
            metadata = json.load(response)
    except (OSError, json.JSONDecodeError) as exc:
        raise StableUpdateError(
            f"Could not verify the latest PyPI release: {exc}"
        ) from exc

    published = []
    for version, files in metadata.get("releases", {}).items():
        match = VERSION.fullmatch(version)
        if match is None or not any(not item.get("yanked", False) for item in files):
            continue
        published.append(
            (
                tuple(int(match.group(part)) for part in ("major", "minor", "patch")),
                version,
            )
        )
    if not published:
        raise StableUpdateError("PyPI returned no non-yanked final NMR releases.")
    return max(published)[1]


def _source_plugin_version(source: str) -> str:
    tree = ast.parse(source)
    for node in tree.body:
        if not isinstance(node, ast.ClassDef) or node.name != "NMRPlugin":
            continue
        for statement in node.body:
            if not isinstance(statement, ast.Assign):
                continue
            if (
                any(
                    isinstance(target, ast.Name) and target.id == "version"
                    for target in statement.targets
                )
                and isinstance(statement.value, ast.Constant)
                and isinstance(statement.value.value, str)
            ):
                return statement.value.value
    raise StableUpdateError(f"Could not find NMRPlugin.version in {PLUGIN_SOURCE}.")


def _version_at(revision: str) -> str:
    try:
        metadata = tomllib.loads(_git("show", f"{revision}:pyproject.toml"))
        if "version" in metadata["project"].get("dynamic", []):
            # New releases derive their version from the exact NMR tag. Never
            # execute code from a historical revision to inspect its identity.
            tag = _git(
                "describe",
                "--tags",
                "--exact-match",
                "--match",
                "spectrochempy-nmr-v[0-9]*",
                revision,
            )
            return tag.removeprefix("spectrochempy-nmr-v")
        return _source_plugin_version(_git("show", f"{revision}:{PLUGIN_SOURCE}"))
    except StableUpdateError as exc:
        raise StableUpdateError(
            f"Could not read the plugin version at {revision}: {exc}"
        ) from exc


def _selector_is_present(revision: str | None) -> bool:
    try:
        if revision is None:
            template = Path("docs/_templates/nmr-version-switcher.html").read_text(
                encoding="utf-8"
            )
            conf = Path("docs/conf.py").read_text(encoding="utf-8")
            script = Path("docs/_static/js/nmr-version-switcher.js").read_text(
                encoding="utf-8"
            )
        else:
            template = _git(
                "show", f"{revision}:docs/_templates/nmr-version-switcher.html"
            )
            conf = _git("show", f"{revision}:docs/conf.py")
            script = _git("show", f"{revision}:docs/_static/js/nmr-version-switcher.js")
    except StableUpdateError:
        return False
    except OSError:
        return False
    return (
        "nmr-version-switcher" in template
        and '"navbar-logo", "nmr-version-switcher"' in conf
        and "readthedocs-addons-data-ready" in script
    )


def _check_tag(remote: str, tag: str) -> tuple[str, str]:
    version = _release_tag_version(tag)
    release_commit = _git("rev-parse", f"refs/tags/{tag}^{{commit}}")
    metadata = tomllib.loads(_git("show", f"{release_commit}:pyproject.toml"))
    plugin_version = _version_at(release_commit)
    project_version = str(metadata["project"].get("version", plugin_version))
    if project_version != version or plugin_version != version:
        raise StableUpdateError(
            f"Release tag {tag} is inconsistent: tag={version}, "
            f"pyproject={project_version}, NMRPlugin.version={plugin_version}."
        )
    if not _git("ls-remote", remote, f"refs/tags/{tag}"):
        raise StableUpdateError(f"Release tag {tag} is not present on {remote}.")
    return version, release_commit


def _stable_sha(remote: str, branch: str) -> str | None:
    result = _git("ls-remote", "--heads", remote, f"refs/heads/{branch}")
    if not result:
        return None
    return result.split("\t", maxsplit=1)[0]


def _ensure_ancestor(ancestor: str, descendant: str, description: str) -> None:
    result = subprocess.run(
        ["git", "merge-base", "--is-ancestor", ancestor, descendant],
        check=False,
        capture_output=True,
        text=True,
    )
    if result.returncode:
        raise StableUpdateError(
            f"{description}: {ancestor} is not an ancestor of {descendant}; "
            "refusing to move RTD stable."
        )


def _bootstrap_commit(release_commit: str, source_ref: str, version: str) -> str:
    metadata = tomllib.loads(_git("show", f"{release_commit}:pyproject.toml"))
    if "version" in metadata["project"].get("dynamic", []):
        if not _selector_is_present(release_commit):
            raise StableUpdateError(
                "SCM-versioned releases must contain the version selector at "
                "their release tag; a bootstrap overlay would change the version."
            )
        return release_commit
    _git("checkout", "--detach", release_commit)
    for path in OVERLAY_FILES:
        if not _has_object(f"{source_ref}:{path}"):
            raise StableUpdateError(
                f"Selector overlay file {path} is missing at {source_ref}."
            )
        _git("checkout", source_ref, "--", path)

    # Check the resulting worktree rather than requiring the release tag itself
    # to contain the selector (the initial v0.7.0 tag predates it).
    if not _selector_is_present(None):
        raise StableUpdateError("The selector overlay is incomplete.")

    if _version_at("HEAD") != version:
        raise StableUpdateError(
            "The selector overlay changed the plugin release version; refusing "
            "to seed stable from a different package version."
        )

    _git("add", "--", *OVERLAY_FILES)
    if _git("diff", "--cached", "--name-only"):
        _git(
            "-c",
            f"user.name={BOT_NAME}",
            "-c",
            f"user.email={BOT_EMAIL}",
            "commit",
            "-m",
            f"DOC: add version selector to stable {version} docs",
        )
    return _git("rev-parse", "HEAD")


def update_stable(
    tag: str,
    *,
    remote: str = "origin",
    branch: str = "stable",
    source_branch: str = "master",
    manual_bootstrap: bool = False,
) -> str:
    """Create or safely advance the stable branch and return its target SHA."""
    _git("fetch", "--force", "--tags", remote)
    _git(
        "fetch",
        "--force",
        remote,
        f"refs/heads/{source_branch}:refs/remotes/{remote}/{source_branch}",
    )

    version, release_commit = _check_tag(remote, tag)
    candidate = _version_tuple(version)
    latest_published = _latest_published_version()
    if version != latest_published:
        raise StableUpdateError(
            f"Stable documentation must use the latest final PyPI release "
            f"({latest_published}), not {version}."
        )
    stable_sha = _stable_sha(remote, branch)
    source_ref = f"refs/remotes/{remote}/{source_branch}"

    if stable_sha is None:
        target = _bootstrap_commit(release_commit, source_ref, version)
        expected = ""
    else:
        _git(
            "fetch",
            "--force",
            remote,
            f"refs/heads/{branch}:refs/remotes/{remote}/{branch}",
        )
        stable_version = _version_at(stable_sha)
        stable_tuple = _version_tuple(stable_version)
        if candidate < stable_tuple:
            raise StableUpdateError(
                f"Release {version} is older than RTD stable {stable_version}; "
                "refusing to rewind the stable documentation."
            )

        stable_tag = f"spectrochempy-nmr-v{stable_version}"
        stable_tag_commit = _git(
            "rev-parse", f"refs/tags/{stable_tag}^{{commit}}", check=False
        )
        if not stable_tag_commit:
            raise StableUpdateError(
                f"Current RTD stable version {stable_version} has no release tag "
                f"{stable_tag}; refusing to update it."
            )

        if candidate == stable_tuple:
            _ensure_ancestor(
                release_commit,
                stable_sha,
                "The stable branch already has this version but does not descend "
                "from its release tag",
            )
            if not _selector_is_present(stable_sha):
                raise StableUpdateError(
                    "The existing stable branch does not contain the NMR version "
                    "selector; refusing to treat it as initialized."
                )
            print(f"stable already points to release {version}; no update needed.")
            return stable_sha

        _ensure_ancestor(
            stable_tag_commit,
            release_commit,
            "The new release does not descend from the current stable release",
        )
        if not _selector_is_present(release_commit):
            raise StableUpdateError(
                f"Release {tag} does not include the version selector. Merge the "
                "selector documentation before publishing a final release."
            )
        target = release_commit
        expected = stable_sha

    lease = f"--force-with-lease=refs/heads/{branch}:{expected}"
    _git("push", lease, remote, f"{target}:refs/heads/{branch}")
    print(f"Updated RTD branch {branch} to NMR release {version} ({target}).")
    return target


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--release-tag", required=True)
    parser.add_argument("--remote", default="origin")
    parser.add_argument("--branch", default="stable")
    parser.add_argument("--source-branch", default="master")
    parser.add_argument(
        "--manual-bootstrap",
        action="store_true",
        help="verify the selected tag is the latest final release on PyPI",
    )
    args = parser.parse_args(argv)
    try:
        update_stable(
            args.release_tag,
            remote=args.remote,
            branch=args.branch,
            source_branch=args.source_branch,
            manual_bootstrap=args.manual_bootstrap,
        )
    except (StableUpdateError, KeyError, OSError, tomllib.TOMLDecodeError) as exc:
        print(f"::error::{exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
