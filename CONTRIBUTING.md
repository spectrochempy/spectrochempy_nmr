# Contributing to SpectroChemPy NMR

## Commit and pull-request prefixes

Use the SpectroChemPy prefix vocabulary for commit subjects and pull-request
titles:

| Prefix   | Usage                               |
| -------- | ----------------------------------- |
| `ENH:`   | User-facing enhancement or feature |
| `FIX:`   | Bug fix                             |
| `DOC:`   | Documentation changes               |
| `TEST:`  | Test addition or modification       |
| `CI:`    | CI/CD and workflow changes          |
| `DEV:`   | Developer tooling                   |
| `PERF:`  | Performance improvement             |
| `MAINT:` | Refactoring, cleanup, maintenance   |
| `REL:`   | Release-related work                |

Use the uppercase prefix followed by a colon, for example:

```text
ENH: normalize Bruker complex 1D acquisitions
FIX: preserve the native axis order
```

`feat:` and other Conventional Commit prefixes are not part of this vocabulary.
Branch names are separate; a branch such as `feat/bruker-normalization` is
unaffected.

The `check-prefix` workflow validates pull-request titles. As in SpectroChemPy,
Dependabot pull requests are exempt, and the `non-standard-prefix` label
explicitly bypasses title validation for an intentional exception.

Install the regular pre-commit hooks from the repository root:

```bash
python -m pip install pre-commit
pre-commit install
```

## Gallery script footer

End every `examples/**/plot_*.py` script with this separate cell. It preserves
the preceding rich output, hides the display block in gallery pages and
notebooks, and keeps figure display available in the downloaded Python script.

```python
# %%

# sphinx_gallery_start_ignore
if __name__ == "__main__":
    scp.show()
# sphinx_gallery_end_ignore
```

## Package version

The NMR package has its own release cycle. `setuptools-scm` derives its
version from `spectrochempy-nmr-v*` Git tags; fetch the full history and tags
before building. At an exact tag the package uses that release version.
Five commits after `spectrochempy-nmr-v0.8.0rc1`, for example, it uses
`0.8.0rc2.dev5`. Uncommitted changes add `+dirty`.

`importlib.metadata.version("spectrochempy-nmr")`,
`spectrochempy_nmr.__version__`, and `NMRPlugin.version` report the installed
package version. Reinstall an editable checkout after new commits to refresh
its metadata. An uninstalled source import reports `0+unknown`.
Wheels and source distributions retain their version without Git at runtime.
The Conda recipe keeps an explicit release version, checked against Git by
the publication workflow and passed to the source build.
Manual artifact builds and TestPyPI accept development versions; official
publication accepts only exact final or RC versions. SCM-versioned releases
must include the documentation version selector at their tag, so stable
documentation can use that exact commit without adding a bootstrap overlay.

## Candidate release notes

Each RC changelog section contains the cumulative changes for its final-release
cycle. Fold the preceding candidate and Unreleased entries into the new RC
section, preserving PR/issue references and scientific qualifications. Keep
only the current candidate heading in the displayed changelog; published tags
retain the historical notes. The final section absorbs the last candidate
without duplicating its entries.
