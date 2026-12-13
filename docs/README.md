# Building the SpectroChemPy NMR documentation

The build is independent of the SpectroChemPy monorepo documentation. From
this repository worktree:

```console
python -m venv .venv
source .venv/bin/activate
python -m pip install -r docs/requirements-rtd.txt
python -m pip install -e .
python -m sphinx -W --keep-going -b html docs docs/_build/html
```

The published runtime pins remain in ``requirements-rtd.txt``. Latest and PR
Read the Docs builds additionally install the immutable Core revision in
``requirements-core-development.txt`` so the new complex-profile example is
executed against its matching Core API. Stable, prerelease and tagged builds
retain their published runtime requirements; those pins must include the
required Core API before a new release is published. This does not change the
plugin's minimum Core requirement or its released-Core CI qualification.

For the same development preview locally, also run:

```console
python -m pip install --no-deps -r docs/requirements-core-development.txt
python -m pip check
```

To test another Core checkout alongside the plugin, install that checkout
explicitly in the isolated environment.

For a tagged build, select the matching source links explicitly:

```console
NMR_DOCS_RELEASE=1 \
NMR_DOCS_GITHUB_REF=spectrochempy-nmr-v0.2.0 \
NMR_CORE_DOCS_URL=https://www.spectrochempy.fr/<compatible-core-version>/ \
python -m sphinx -W --keep-going -b html docs docs/_build/html
```

Replace ``<compatible-core-version>`` with the deployed core documentation
version selected for that release; final-release mode refuses moving
documentation aliases. Final NMR release tags default to the versioned
core 1.4.0 documentation. Activate and
build that core tag on Read the Docs before publishing the tagged NMR docs.

## Opt-in prerelease documentation

NMR 0.8.0rc2 is prepared against Core 1.5.0rc2, pinned by exact version
in `requirements-rtd.txt`. Publish Core RC2 before building the NMR release
documentation or running its remote RC2 qualification. Older stable documentation
keeps its own release requirements; the global minimum Core requirement of
the plugin is unchanged. The new Python fitting interface still requires the
Core 1.5 API. Final NMR qualification must use the final Core before publication.

A published GitHub RC must have a canonical `spectrochempy-nmr-v<version>`
tag, for example `spectrochempy-nmr-v0.8.0rc2`, and `prerelease=true`. The package jobs validate that agreement; Conda
uses only `spectrocat/label/prerelease`. Finals use `main` and the existing
final-only stable documentation workflow.

The RC documentation job runs only after a published RC and successful PyPI
upload. Configure the existing `RTD_STABLE_PUSH_TOKEN` and an
`NMR_RTD_API_TOKEN` authorized for the `spectrochempy-nmr` RTD project **before
publishing**. The job checks both credentials before changing a branch. No
credential value belongs in this repository. A draft PR or draft release does
not create or advance any documentation channel.

The job advances only `prerelease` to the exact RC tag with ancestry, version
ordering and lease checks. It checks RTD `latest`/`master`, `stable`/`stable`
and a default other than `prerelease`, synchronizes versions, activates and
unhides the native `prerelease` branch, then explicitly requests its build.
First-time RTD registration is asynchronous; waiting is bounded at three
minutes. Rerunning the same published event is idempotent and can finish a
previous activation/build attempt. An older RC cannot rewind the channel or
revive it after the final version has reached stable.

After a successful build, use `https://nmr.spectrochempy.fr/prerelease/` on
demand. It displays the NMR/Core candidate versions and an RC banner; it is
not the default and is marked noindex. Candidate Core links deliberately use
the Core prerelease documentation channel while its runtime remains pinned.
The updated header selector lists `stable`, `latest dev` and an active, built,
visible `prerelease`, with page-preserving navigation and index fallback.
Historical stable HTML keeps its frozen header; RTD's native version flyout
also exposes active built versions without moving the stable source branch.

For a local RC preview, use an immutable checkout reference:

```console
NMR_DOCS_RELEASE=1 NMR_DOCS_GITHUB_REF=<40-character-commit> \
NMR_CORE_DOCS_URL=https://www.spectrochempy.fr/prerelease/ \
python -m sphinx -W --keep-going -D nbsphinx_execute=never -b html docs docs/_build/rc
```

At preparation time the live project has active `latest` and `stable` and
default `latest`; no RC channel is claimed to exist before publication.
Check the native RC build, installed versions, banner, menu, examples and
unchanged stable/default routes before declaring hosted qualification complete.

The gallery is non-executing by default for quick local documentation checks.
To execute the public gallery examples with the approved immutable fixtures:

```console
python docs/fetch_gallery_data.py
NMR_DOCS_EXECUTE=1 python -m sphinx -W --keep-going -b html docs docs/_build/html
```

RTD sets `READTHEDOCS=True`; the configuration then executes the gallery after
the pre-build fixture fetch. See `docs/fixtures.md` for provenance and licensing.

Record the tested environment with:

```console
python -m pip freeze > docs/build-manifest.txt
```

`docs/build-manifest.txt` is a local build record and is not required as a
source dependency. It must not be used as an installation requirements file.
