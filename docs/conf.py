"""Standalone Sphinx configuration for the SpectroChemPy NMR documentation."""

from __future__ import annotations

import os
import re
import sys
from pathlib import Path


DOCS = Path(__file__).parent
PROJECT = DOCS.parent
sys.path.insert(0, str(PROJECT / "src"))

project = "SpectroChemPy NMR"
copyright = "2014-2026, Laboratoire Catalyse et Spectrochimie (LCS)"

import spectrochempy  # noqa: E402
import spectrochempy_nmr  # noqa: E402

_rtd_tag = os.environ.get("READTHEDOCS_GIT_IDENTIFIER", "")
_rtd_version = os.environ.get("READTHEDOCS_VERSION", "")
_nmr_stable_fallback_slug = os.environ.get("NMR_DOCS_STABLE_SLUG", "stable")
_release_tag = f"spectrochempy-nmr-v{spectrochempy_nmr.NMRPlugin.version}"
_tagged_release = _rtd_tag == _release_tag
_stable_build = _rtd_version == _nmr_stable_fallback_slug
_prerelease_build = bool(
    re.fullmatch(r"\d+\.\d+\.\d+rc[1-9]\d*", spectrochempy_nmr.NMRPlugin.version)
) and (
    _rtd_version == "prerelease"
    or _tagged_release
    or bool(os.environ.get("NMR_DOCS_RELEASE"))
)
_release_build = (
    bool(os.environ.get("NMR_DOCS_RELEASE"))
    or _tagged_release
    or _stable_build
    or _prerelease_build
)
github_ref = os.environ.get("NMR_DOCS_GITHUB_REF", "").strip() or (
    _rtd_tag
    if _tagged_release
    else os.environ.get("READTHEDOCS_GIT_COMMIT_HASH", "")
    if _stable_build or _prerelease_build
    else "master"
)
version = spectrochempy_nmr.NMRPlugin.version if _release_build else "Unreleased"
release = version
_nmr_version_label = version if _release_build else "dev"
language = "en"
master_doc = "index"
source_suffix = ".rst"
exclude_patterns = [
    "_build",
    "_static",
    "conf.py",
    "fetch_gallery_data.py",
    "generate_reader_inputs.py",
    "install_development_core.py",
    "**.ipynb_checkpoints",
    # Sphinx-Gallery renders the paired RST for these downloads.
    "examples/gallery/**/*.ipynb",
    "examples/gallery/**/*.py",
]
templates_path = ["_templates"]

core_docs_url = os.environ.get(
    "NMR_CORE_DOCS_URL",
    (
        "https://www.spectrochempy.fr/prerelease/"
        if _prerelease_build
        else "https://www.spectrochempy.fr/1.4.0/"
        if _tagged_release or _stable_build
        else "https://www.spectrochempy.fr/latest/"
    ),
).rstrip("/")
if _release_build:
    core_docs_version = core_docs_url.rsplit("/", maxsplit=1)[-1]
    immutable_ref = re.fullmatch(r"[0-9a-f]{40}", github_ref) or re.fullmatch(
        r"spectrochempy-nmr-v\d+\.\d+\.\d+(?:rc[1-9]\d*)?(?:[-+][0-9A-Za-z.-]+)?",
        github_ref,
    )
    if not immutable_ref:
        raise RuntimeError(
            "release builds require a commit SHA or spectrochempy-nmr-vX.Y.Z tag"
        )
    if not (
        _prerelease_build and core_docs_version == "prerelease"
    ) and not re.fullmatch(
        r"(?:(?:spectrochempy-)?v)?\d+\.\d+(?:\.\d+)?(?:rc[1-9]\d*)?(?:[-+][0-9A-Za-z.-]+)?",
        core_docs_version,
    ):
        raise RuntimeError("release builds require a fixed NMR_CORE_DOCS_URL")

_nmr_docs_root_url = (
    os.environ.get(
        "NMR_DOCS_ROOT_URL", "https://www.spectrochempy.fr/projects/nmr/"
    ).rstrip("/")
    + "/"
)

extensions = [
    "sphinx.ext.autodoc",
    "sphinx.ext.autosummary",
    "sphinx.ext.intersphinx",
    "sphinx.ext.napoleon",
    "sphinx.ext.viewcode",
    "sphinx.ext.githubpages",
    "sphinx_gallery.gen_gallery",
    "sphinx_codeautolink",
    "nbsphinx",
    "sphinxcontrib.bibtex",
]

codeautolink_concat_default = True
# The public reference documents Experiment under its re-exported name.
codeautolink_inventory_map = {
    f"spectrochempy_nmr.experiment.Experiment.{method}": f"spectrochempy_nmr.Experiment.{method}"
    for method in vars(spectrochempy_nmr.Experiment)
    if not method.startswith("_")
}
codeautolink_inventory_map.update(
    {
        "spectrochempy_nmr._resolve_read.<locals>.read": "spectrochempy_nmr.read",
        **{
            alias: f"spectrochempy_nmr.{name}"
            for name in ("read_agilent", "read_jeol", "read_simpson", "read_topspin")
            for alias in (
                f"spectrochempy.nmr.{name}",
                f"spectrochempy_nmr.readers.{name}.{name}",
            )
        },
        "spectrochempy.core.dataset.nddataset.NDDataset.plot": "spectrochempy.NDDataset.plot",
        "spectrochempy_nmr.processing.autophase.autophase": "spectrochempy_nmr.autophase",
        "spectrochempy_nmr.profiles.lorentzian": "spectrochempy_nmr.lorentzian",
        "spectrochempy_nmr.profiles.gaussian": "spectrochempy_nmr.gaussian",
        "spectrochempy_nmr.profiles.voigt": "spectrochempy_nmr.voigt",
        "spectrochempy_nmr.profiles.pseudovoigt": "spectrochempy_nmr.pseudovoigt",
    }
)

bibtex_bibfiles = ["bibliography.bib"]
bibtex_default_style = "plain"
bibtex_reference_style = "author_year"

autosummary_generate = True

autodoc_default_options = {
    "members": True,
    "undoc-members": False,
    "show-inheritance": True,
}
autodoc_typehints = "description"
autodoc_member_order = "bysource"
napoleon_google_docstring = False
napoleon_numpy_docstring = True

# The core inventory is deliberately external: this project does not import the
# core documentation tree or use its build scripts.
intersphinx_mapping = {
    "core": (f"{core_docs_url}/", None),
    "python": ("https://docs.python.org/3", None),
    "numpy": ("https://numpy.org/doc/stable/", None),
}

nbsphinx_execute = "always"
nbsphinx_custom_formats = {".py": ["jupytext.reads", {"fmt": "py:percent"}]}

html_theme = "pydata_sphinx_theme"
html_title = f"{project} {release}"
html_logo = "_static/scpy.png"
html_favicon = "_static/scpy.ico"
html_static_path = ["_static"]
html_css_files = ["css/nmr.css"]
html_sidebars = {"index": ["sidebar-home.html"]}
html_theme_options = {
    "navbar_align": "left",
    "logo": {"text": "NMR"},
    "navbar_start": ["navbar-logo", "nmr-version-switcher"],
    "navbar_end": ["theme-switcher", "navbar-icon-links"],
    "navbar_persistent": ["search-button-field"],
    "header_links_before_dropdown": 6,
    "navigation_depth": 4,
    "show_nav_level": 1,
    "show_toc_level": 2,
    "collapse_navigation": False,
    "use_edit_page_button": True,
    "search_bar_text": "Search NMR and SpectroChemPy...",
    "icon_links": [
        {
            "name": "SpectroChemPy",
            "url": f"{core_docs_url}/",
            "icon": "fa-solid fa-house",
        },
        {
            "name": "GitHub",
            "url": "https://github.com/spectrochempy/spectrochempy_nmr",
            "icon": "fa-brands fa-github",
        },
    ],
}
html_context = {
    "core_docs_url": core_docs_url,
    "nmr_docs_noindex": os.environ.get("NMR_DOCS_NOINDEX") == "1" or _prerelease_build,
    "nmr_rtd_project_slug": os.environ.get("READTHEDOCS_PROJECT", "spectrochempy-nmr"),
    "nmr_search_version": _rtd_version or ("stable" if _release_build else "latest"),
    "nmr_search_label": release if _release_build else "latest",
    "core_search_version": core_docs_url.rsplit("/", maxsplit=1)[-1],
    "nmr_docs_root_url": _nmr_docs_root_url,
    "nmr_stable_fallback_slug": _nmr_stable_fallback_slug,
    "nmr_stable_fallback_url": (f"{_nmr_docs_root_url}{_nmr_stable_fallback_slug}/"),
    "nmr_latest_fallback_url": f"{_nmr_docs_root_url}latest/",
    "nmr_version_label": _nmr_version_label,
    "default_mode": "light",
    "display_github": True,
    "github_user": "spectrochempy",
    "github_repo": "spectrochempy_nmr",
    # Set NMR_DOCS_GITHUB_REF to a release tag for historical builds. Release
    # builds reject the moving default unless this is set explicitly.
    "github_version": github_ref,
    "doc_path": "docs",
}
if _prerelease_build:
    html_theme_options["announcement"] = (
        f"Release-candidate documentation: NMR {release}, Core {spectrochempy.__version__}. "
        f'<a href="{_nmr_docs_root_url}{_nmr_stable_fallback_slug}/">Stable documentation</a>.'
    )
html_additional_pages = {"local-search": "local-search.html"}

# The public gallery examples are sourced from this checkout. They are rendered
# without execution by default; ``-D plot_gallery=True`` opts into execution.
_examples = PROJECT / "examples"
sphinx_gallery_conf = {
    "examples_dirs": [
        str(_examples / "core" / "c_importer"),
        str(_examples / "processing" / "apodization"),
        str(_examples / "processing" / "nmr"),
        str(_examples / "analysis" / "nmr"),
        str(_examples / "simulation"),
    ],
    "gallery_dirs": [
        "examples/gallery/importer",
        "examples/gallery/apodization",
        "examples/gallery/nmr",
        "examples/gallery/analysis",
        "examples/gallery/simulation",
    ],
    "filename_pattern": r"plot_",
    "plot_gallery": os.environ.get("NMR_DOCS_EXECUTE") == "1"
    or os.environ.get("READTHEDOCS", "").lower() == "true",
    "abort_on_example_error": True,
    "only_warn_on_example_error": False,
    "download_all_examples": False,
    "copyfile_regex": r".*\.seq$",
    "remove_config_comments": True,
}

if os.environ.get("NMR_DOCS_EXECUTE") == "1":
    sphinx_gallery_conf["plot_gallery"] = True


def _set_section_title(app, pagename, templatename, context, doctree):
    """Label the sidebar and menu with the page's top-level toctree title."""
    env = app.env
    context["section_docname"] = env.config.root_doc

    def contains(docname, seen):
        if docname == pagename:
            return True
        if docname in seen:
            return False
        seen.add(docname)
        return any(
            contains(child, seen) for child in env.toctree_includes.get(docname, ())
        )

    for section in env.toctree_includes.get(env.config.root_doc, ()):
        if contains(section, set()):
            context["section_title"] = env.titles[section].astext()
            context["section_docname"] = section
            break


def _refresh_gallery_sources(app):
    app.env.find_files(app.config, app.builder)


def setup(app):
    from sphinx_gallery.docs_resolv import embed_code_links
    from sphinx_gallery.gen_gallery import generate_gallery_rst

    # Let codeautolink handle both galleries and notebooks. The gallery's
    # HTML substitution can otherwise wrap existing links in a second anchor.
    for listener in tuple(app.events.listeners["build-finished"]):
        if listener.handler is embed_code_links:
            app.disconnect(listener.id)

    # Discover the generated pages before codeautolink snapshots the source list.
    for listener in tuple(app.events.listeners["builder-inited"]):
        if listener.handler is generate_gallery_rst:
            app.disconnect(listener.id)
            app.connect("builder-inited", generate_gallery_rst, priority=490)
            break
    app.connect("builder-inited", _refresh_gallery_sources, priority=495)
    app.add_js_file("fold-notebook-input.js", defer="defer")
    app.add_js_file("js/nmr-version-switcher.js", defer="defer")
    app.add_js_file("js/nmr-search.js", defer="defer")
    app.connect("html-page-context", _set_section_title)
