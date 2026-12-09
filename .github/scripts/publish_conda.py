"""Upload immutable NMR packages to the label derived from a published release."""

import argparse
import hashlib
import io
import json
import os
import subprocess
import tarfile
import time
import zipfile
from pathlib import Path
from urllib.request import urlopen

from release_contract import published

API = "https://api.anaconda.org/package/spectrocat/spectrochempy-nmr/files"


def index(path):
    if path.name.endswith(".conda"):
        import zstandard

        with zipfile.ZipFile(path) as archive:
            names = [
                name
                for name in archive.namelist()
                if name.startswith("info-") and name.endswith(".tar.zst")
            ]
            if len(names) != 1:
                raise ValueError("Expected one Conda info archive")
            with zstandard.ZstdDecompressor().stream_reader(
                io.BytesIO(archive.read(names[0]))
            ) as reader:
                with tarfile.open(fileobj=reader, mode="r|") as info:
                    for member in info:
                        if member.name == "info/index.json" and member.isfile():
                            return json.load(info.extractfile(member))
    else:
        with tarfile.open(path) as archive:
            member = archive.getmember("info/index.json")
            if member.isfile():
                return json.load(archive.extractfile(member))
    raise ValueError("Missing Conda index metadata")


def remote_state(path, version, label):
    with urlopen(API, timeout=30) as response:
        rows = [row for row in json.load(response) if row.get("version") == version]
    if not rows:
        return False
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    if len(rows) != 1 or any(
        row.get("basename") != f"noarch/{path.name}"
        or row.get("sha256") != digest
        or set(row.get("labels", [])) != {label}
        for row in rows
    ):
        raise ValueError(
            "Published version differs in filename, hash or labels; refusing overwrite"
        )
    return True


def upload(event, live, path, *, requested_label=None, delay=10):
    route = published(event, live)
    version, label = route["version"], route["label"]
    if requested_label is not None and requested_label != label:
        raise ValueError("Requested label disagrees with the canonical release")
    metadata = index(path)
    if (
        metadata.get("name") != "spectrochempy-nmr"
        or metadata.get("version") != version
        or metadata.get("subdir") != "noarch"
        or not path.name.startswith(f"spectrochempy-nmr-{version}-")
    ):
        raise ValueError("Artifact metadata disagrees with the release")
    if remote_state(path, version, label):
        return
    token = os.environ.get("ANACONDA_API_TOKEN")
    if not token:
        raise ValueError("ANACONDA_API_TOKEN is required")
    result = subprocess.run(
        [
            "anaconda",
            "--token",
            token,
            "upload",
            "--user",
            "spectrocat",
            "--label",
            label,
            str(path),
        ],
        check=False,
    )
    for attempt in range(12):
        if remote_state(path, version, label):
            return
        if result.returncode:
            raise RuntimeError("Conda upload failed")
        if attempt < 11:
            time.sleep(delay)
    raise RuntimeError("Uploaded artifact not confirmed by the registry")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("event", type=Path)
    parser.add_argument("live", type=Path)
    parser.add_argument("artifact", type=Path)
    parser.add_argument("--label")
    args = parser.parse_args()
    upload(
        json.loads(args.event.read_text()),
        json.loads(args.live.read_text()),
        args.artifact,
        requested_label=args.label,
    )


if __name__ == "__main__":
    main()
