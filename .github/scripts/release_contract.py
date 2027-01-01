"""Canonical NMR final/RC routing shared by the publication workflows."""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

PREFIX = "spectrochempy-nmr-v"
NUMBER = r"(?:0|[1-9][0-9]*)"
VERSION = re.compile(rf"{NUMBER}\.{NUMBER}\.{NUMBER}(?:rc[1-9][0-9]*)?")
DEVELOPMENT_VERSION = re.compile(rf"{VERSION.pattern}\.dev{NUMBER}")


def describe(version):
    if not isinstance(version, str) or not VERSION.fullmatch(version):
        raise ValueError("Expected a canonical X.Y.Z or X.Y.ZrcN NMR version")
    candidate = "rc" in version
    return {
        "version": version,
        "tag": PREFIX + version,
        "prerelease": str(candidate).lower(),
        "label": "prerelease" if candidate else "main",
        "core": (
            "1.5.0rc1"
            if version == "0.8.0rc1"
            else "1.5.0rc2"
            if version in {"0.8.0rc2", "0.8.0rc3"}
            else "1.5.0rc3"
            if candidate
            else "1.5.1"
            if version == "0.8.1"
            else "1.5.0"
        ),
        "conda_channels": (
            "-c spectrocat/label/prerelease -c spectrocat -c conda-forge"
            if candidate
            else "-c spectrocat -c conda-forge"
        ),
    }


def version_key(version):
    describe(version)
    base, _, rc = version.partition("rc")
    return (*map(int, base.split(".")), not bool(rc), int(rc or 0))


def describe_build(version):
    """Qualify development artifacts without assigning a production route."""
    if isinstance(version, str) and DEVELOPMENT_VERSION.fullmatch(version):
        return {"version": version, "core": "1.5.0rc3"}
    return describe(version)


def published(event, live=None):
    release = event.get("release", {})
    tag = release.get("tag_name", "")
    if not isinstance(tag, str) or not tag.startswith(PREFIX):
        raise ValueError("Not an NMR release tag")
    route = describe(tag.removeprefix(PREFIX))
    if (
        event.get("action") != "published"
        or release.get("draft") is not False
        or not isinstance(release.get("published_at"), str)
        or not release["published_at"].strip()
        or not isinstance(release.get("prerelease"), bool)
        or str(release["prerelease"]).lower() != route["prerelease"]
    ):
        raise ValueError(
            "A published release with an agreeing prerelease flag is required"
        )
    if live is not None:
        other = published({"action": "published", "release": live})
        if not release.get("id") or release["id"] != live.get("id") or route != other:
            raise ValueError("Live release identity or routing changed")
    return route


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("version", nargs="?")
    parser.add_argument("--event", type=Path)
    parser.add_argument("--live", type=Path)
    parser.add_argument("--build", action="store_true")
    args = parser.parse_args()
    route = (
        published(
            json.loads(args.event.read_text()),
            json.loads(args.live.read_text()) if args.live else None,
        )
        if args.event
        else describe_build(args.version)
        if args.build
        else describe(args.version)
    )
    for key, value in route.items():
        print(f"{key}={value}")


if __name__ == "__main__":
    main()
