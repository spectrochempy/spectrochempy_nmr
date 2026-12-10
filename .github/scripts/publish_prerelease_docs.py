"""Advance and explicitly build the opt-in RTD channel after an NMR RC publication."""

import argparse
import json
import os
import time
import tomllib
from pathlib import Path
from urllib.error import HTTPError
from urllib.parse import urljoin
from urllib.request import HTTPRedirectHandler
from urllib.request import Request
from urllib.request import build_opener

import update_rtd_stable as git
from release_contract import PREFIX
from release_contract import published
from release_contract import version_key

API = "https://app.readthedocs.org/api/v3/projects/spectrochempy-nmr/"


class NoRedirects(HTTPRedirectHandler):
    def redirect_request(self, *args, **kwargs):
        return None


class Client:
    def __init__(self, token):
        self.token = token
        self.opener = build_opener(NoRedirects())

    def request(self, method, path, data=None):
        url = urljoin(API, path)
        if not url.startswith(API):
            raise ValueError("RTD request leaves the NMR project")
        request = Request(
            url,
            method=method,
            data=json.dumps(data).encode() if data is not None else None,
            headers={"Accept": "application/json", "Content-Type": "application/json"},
        )
        request.add_unredirected_header("Authorization", f"Token {self.token}")
        try:
            with self.opener.open(request, timeout=30) as response:
                body = response.read()
        except HTTPError as exc:
            raise RuntimeError(f"RTD {method} failed with HTTP {exc.code}") from None
        return json.loads(body) if body else None

    def versions(self):
        path, seen, result, count = "versions/?limit=100", set(), [], None
        while path:
            if path in seen:
                raise ValueError("Repeated RTD pagination")
            seen.add(path)
            if not urljoin(API, path).split("?")[0] == API + "versions/":
                raise ValueError("RTD pagination leaves NMR versions")
            page = self.request("GET", path)
            if count is not None and count != page["count"]:
                raise ValueError("RTD inventory changed during pagination")
            count = page["count"]
            result.extend(page["results"])
            path = page["next"]
        if len(result) != count or len({row["slug"] for row in result}) != count:
            raise ValueError("Incomplete RTD version inventory")
        return {row["slug"]: row for row in result}


def check_project(client):
    versions = client.versions()
    latest, stable = versions.get("latest", {}), versions.get("stable", {})
    if latest.get("type") != "branch" or latest.get("identifier") != "master":
        raise ValueError("RTD latest must track master")
    if (
        stable.get("type") != "branch"
        or stable.get("verbose_name") != "stable"
        or stable.get("ref") not in (None, "stable")
    ):
        raise ValueError("RTD stable must track the stable branch")
    if client.request("GET", "").get("default_version") == "prerelease":
        raise ValueError("Prerelease must not be the default documentation")


def branch_plan(route, remote="origin"):
    git._git("fetch", "--tags", remote)
    sha = git._git("rev-parse", f"refs/tags/{route['tag']}^{{commit}}")
    metadata = tomllib.loads(git._git("show", f"{sha}:pyproject.toml"))
    plugin_version = git._version_at(sha)
    if (
        metadata["project"].get("version", plugin_version) != route["version"]
        or plugin_version != route["version"]
    ):
        raise ValueError("Tag, project and plugin versions disagree")
    stable = git._stable_sha(remote, "stable")
    if not stable:
        raise ValueError("Existing stable documentation is required")
    stable_version = git._version_at(stable)
    if "rc" in stable_version:
        raise ValueError("Stable documentation must be a final release")
    if version_key(route["version"]) <= version_key(stable_version):
        return None
    stable_tag = git._git("rev-parse", f"refs/tags/{PREFIX}{stable_version}^{{commit}}")
    git._ensure_ancestor(
        stable_tag, sha, "Candidate does not descend from stable release"
    )
    old = git._stable_sha(remote, "prerelease")
    if old:
        previous = git._version_at(old)
        if version_key(previous) > version_key(route["version"]):
            return None
        if previous == route["version"] and old != sha:
            raise ValueError("A released candidate cannot be replaced")
        git._ensure_ancestor(
            old, sha, "Candidate does not descend from current prerelease"
        )
    if not git._selector_is_present(sha):
        raise ValueError("Candidate must contain the documentation selector")
    return {"commit": sha, "previous": old, "version": route["version"]}


def publish(event, live, *, remote="origin", client=None, apply=False, delay=5):
    route = published(event, live)
    if route["prerelease"] != "true":
        raise ValueError("This workflow only advances published NMR candidates")
    plan = branch_plan(route, remote)
    if not apply or plan is None:
        return plan
    if client is None:
        raise ValueError("RTD credentials are required before changing a branch")
    check_project(client)
    if plan["previous"] != plan["commit"]:
        git._git(
            "push",
            f"--force-with-lease=refs/heads/prerelease:{plan['previous'] or ''}",
            remote,
            f"{plan['commit']}:refs/heads/prerelease",
        )
    client.request("POST", "sync-versions/")
    # First-time branch discovery is asynchronous; allow three minutes while
    # keeping the complete workflow bounded by its ten-minute timeout.
    for attempt in range(37):
        version = client.versions().get("prerelease")
        if version:
            break
        if attempt == 36:
            raise RuntimeError(
                "Prerelease branch has not registered on RTD; rerun safely"
            )
        time.sleep(delay)
    if (
        version.get("type") != "branch"
        or version.get("verbose_name") != "prerelease"
        or version.get("ref") not in (None, "prerelease")
    ):
        raise ValueError("RTD prerelease must track its native branch")
    check_project(client)
    client.request("PATCH", "versions/prerelease/", {"active": True, "hidden": False})
    response = client.request("POST", "versions/prerelease/builds/")
    if (
        not response.get("build", {}).get("id")
        or response.get("version", {}).get("slug") != "prerelease"
    ):
        raise RuntimeError("RTD did not confirm the requested prerelease build")
    plan["build"] = response["build"]["id"]
    return plan


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("event", type=Path)
    parser.add_argument("live", type=Path)
    parser.add_argument("--apply", action="store_true")
    args = parser.parse_args()
    client = None
    if args.apply:
        token = os.environ.get("NMR_RTD_API_TOKEN")
        if not token:
            raise ValueError("NMR_RTD_API_TOKEN must be configured before publication")
        client = Client(token)
    print(
        json.dumps(
            publish(
                json.loads(args.event.read_text()),
                json.loads(args.live.read_text()),
                client=client,
                apply=args.apply,
            ),
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
