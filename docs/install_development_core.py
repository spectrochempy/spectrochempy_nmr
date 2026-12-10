"""Use the pinned matching Core for latest and PR documentation builds."""

import os
import subprocess
import sys
from pathlib import Path


def main():
    """Leave release channels on their published runtime requirements."""
    version_type = os.environ.get("READTHEDOCS_VERSION_TYPE")
    latest = (
        version_type == "branch" and os.environ.get("READTHEDOCS_VERSION") == "latest"
    )
    if version_type != "external" and not latest:
        return
    requirement = Path(__file__).with_name("requirements-core-development.txt")
    subprocess.run(
        [sys.executable, "-m", "pip", "install", "--no-deps", "-r", str(requirement)],
        check=True,
    )
    subprocess.run([sys.executable, "-m", "pip", "check"], check=True)


if __name__ == "__main__":
    main()
