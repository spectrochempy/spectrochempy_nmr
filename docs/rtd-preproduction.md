# RTD preproduction plan

This repository configuration is prepared for a separate Read the Docs
Community project, provisionally named `spectrochempy-nmr`. No RTD project,
custom domain, parent/subproject association, DNS record, or core project
setting is created or changed by this phase.

## Current build contract

`.readthedocs.yaml` uses Ubuntu 24.04, Python 3.13, Sphinx's native HTML build,
and `fail_on_warning`. The RTD pre-build job fetches only the verified gallery
fixtures documented in `docs/fixtures.md`. `docs/requirements-rtd.txt` pins
the published core (`spectrochempy==1.1.4`); the NMR
package is installed from the checkout being built. Sphinx-Gallery executes the
six approved examples on RTD; local builds remain non-executing unless
`NMR_DOCS_EXECUTE=1` is set. No experimental 2D fixtures are fetched.

The RTD HTML job uses a serialized Sphinx invocation instead of RTD's default
`-j auto`: the parallel invocation reproduced a shared plugin-metadata failure
in the relaxation example, while the same clean environment passes serially.
This is a targeted reliability constraint, not a scientific-code change.

The local phase-1 validation used core `1.1.4.dev21` from a checkout. The RTD
resolution is intentionally recorded separately because that development core
revision is not a published installable dependency.

## RTD project setup, after explicit authorization

1. Verify that the `spectrochempy-nmr` project slug is available, or inspect
   the existing project before changing anything.
2. Create/connect only the standalone NMR repository.
3. Set the default branch to `master` (or the chosen development branch),
   enable pull-request builds, and keep the project public if appropriate.
4. Build the default branch and inspect the HTML, `objects.inv`, gallery and
   build log before activating any release version.
5. Do not associate the project with the core as a subproject in this phase.

RTD pull-request previews are not indexed by RTD search; link and page checks
must therefore be performed directly on the preview URL.

## Version policy

RTD creates `latest` from the configured default branch. The tag
`spectrochempy-nmr-v0.2.0` is a package release tag, but it predates the
standalone documentation and contains neither `docs/` nor `.readthedocs.yaml`.
It must not be activated or presented as the first stable documentation build.

RTD's automatic stable detection is based on semantic-version-compatible tag
names. The prefixed `spectrochempy-nmr-v0.2.0` tag must therefore be handled
explicitly; the prefix is not a SemVer tag and RTD will not create a stable
version from it. Existing tags must not be rewritten.

The NMR `stable` version is a real Git branch. The first branch build is
bootstrapped from a published final tag with only the current selector files
overlaid, so the release's plugin source and guide content remain unchanged.
After bootstrap, activate the `stable` branch in the RTD dashboard once at
<https://app.readthedocs.org/dashboard/spectrochempy-nmr/version/stable/edit/>.
RTD builds the version when it is activated. The `publish.yml` workflow then
advances the branch after each successful final PyPI release; release
candidates and older reruns cannot move it backwards.
Every update, automatic or manual, verifies that the requested tag is the
latest non-yanked final release on PyPI before changing the branch.
The Sphinx configuration treats RTD's `stable` build as a release build and
uses its immutable checked-out commit for source links.

For the initial v0.7.0 bootstrap, run the `Build and publish NMR package`
workflow manually from `master` with `publish_to=none`,
`update_docs_stable=true`, and `release_tag=spectrochempy-nmr-v0.7.0`. This
builds and tests the package but does not publish it. Then activate the new
`stable` version at the dashboard URL above; its first documentation build is
triggered there.

Before running the bootstrap, configure the repository Actions secret
`RTD_STABLE_PUSH_TOKEN` with a dedicated GitHub fine-grained token restricted
to this repository, with **Contents** and **Workflows** read/write permissions.
The built-in `GITHUB_TOKEN` cannot create the branch from the older release
tree because that tree contains workflow files. Only the stable-update job
uses the dedicated token; it also permits the push to reach the RTD webhook.

The version selector shows the compact release number on stable pages (e.g.
`0.7.0`) and a short development label (`latest dev`), while routing stable
readers through the managed branch. The long release tag remains available as
an immutable archive URL.

For historical builds, use a documentation-bearing revision with exact core,
NMR, Hypercomplex and documentation dependencies. Never substitute `latest`
or a mutable branch for an archived dependency or Intersphinx inventory.

## Local validation and measurements

Validate the RTD-equivalent dependency resolution with::

   python -m venv /tmp/opencode/nmr-rtd-venv
   . /tmp/opencode/nmr-rtd-venv/bin/activate
   python -m pip install -r docs/requirements-rtd.txt
   python -m pip install .
   python docs/fetch_gallery_data.py
   NMR_DOCS_EXECUTE=1 time python -m sphinx -W --keep-going -b html docs docs/_build/html

Record Python, installed package versions, wall time, six execution summaries,
gallery generation time, and peak resource information from the RTD build log.
Do not infer a cost reduction from a single local measurement.

The Phase 2b local evidence is recorded in `docs/phase2b-validation.md`.
