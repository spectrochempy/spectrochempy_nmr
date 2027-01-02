# ruff: noqa: PLC0415 — defer imports in plugin methods to avoid startup cost
"""NMR readers and tools plugin for SpectroChemPy."""

from __future__ import annotations

import re
from collections.abc import Callable
from importlib import import_module
from importlib.metadata import PackageNotFoundError
from importlib.metadata import distribution
from importlib.metadata import version as distribution_version
from os import PathLike
from pathlib import Path

from spectrochempy.api.plugins import CORE_PLUGIN_API_VERSION
from spectrochempy.api.plugins import PluginCapability
from spectrochempy.api.plugins import SpectroChemPyPlugin
from spectrochempy.plugins.proxies import lazy_proxy
from spectrochempy.utils.exceptions import SpectroChemPyError


try:
    __version__ = distribution_version("spectrochempy-nmr")
except PackageNotFoundError:
    __version__ = "0+unknown"


def _check_nmrglue_installation() -> None:
    """Detect overlapping distributions without importing their shared package."""
    try:
        distribution("nmrglue")
        distribution("nmrglue-ng")
    except PackageNotFoundError:
        return

    msg = (
        "SpectroChemPy NMR detected both nmrglue and nmrglue-ng in this "
        "environment. Both distributions install the same Python package. "
        "Use a separate environment for the original nmrglue, or repair this "
        "installation as described in the NMR installation guide: "
        "https://www.spectrochempy.fr/projects/nmr/latest/getting_started/installation.html"
    )
    raise SpectroChemPyError(msg)


def _resolve_read_topspin():
    """Lazily import and return the real ``read_topspin`` function."""
    _check_nmrglue_installation()
    from .readers.read_topspin import read_topspin  # noqa: PLC0415

    return read_topspin


def _resolve_read_agilent():
    """Lazily import and return the real ``read_agilent`` function."""
    _check_nmrglue_installation()
    from .readers.read_agilent import read_agilent  # noqa: PLC0415

    return read_agilent


def _resolve_read_jeol():
    """Lazily import and return the real ``read_jeol`` function."""
    _check_nmrglue_installation()
    from .readers.read_jeol import read_jeol  # noqa: PLC0415

    return read_jeol


def _resolve_read_simpson():
    """Lazily import and return the real ``read_simpson`` function."""
    _check_nmrglue_installation()
    from .readers.read_simpson import read_simpson  # noqa: PLC0415

    return read_simpson


def _ensure_jeol_filetype_registered() -> None:
    """Register the plugin-owned JEOL key in the legacy importer registry."""
    from spectrochempy.core.readers.filetypes import registry  # noqa: PLC0415

    known = {name for name, _description in registry.filetypes}
    if "jeol" not in known:
        registry.register_filetype(
            "jeol",
            "JEOL JDF NMR data files",
            aliases=["jdf"],
        )


def _ensure_simpson_filetype_registered() -> None:
    """Register the plugin-owned SIMPSON key in the legacy importer registry."""
    from spectrochempy.core.readers.filetypes import registry  # noqa: PLC0415

    known = {name for name, _description in registry.filetypes}
    if "simpson" not in known:
        registry.register_filetype(
            "simpson",
            "SIMPSON NMR simulation data files",
            aliases=["spe", "fid", "in"],
        )


def _read_interop(
    path,
    *,
    profile=None,
    read_options=None,
    normalize_options=None,
    conversion_profile=None,
):
    from nmrglue import interop

    from .interop import from_interop

    stored = interop.read(path, profile=profile, **(read_options or {}))
    normalized = interop.normalize(stored, **(normalize_options or {}))
    from .readers._metadata import complete_states_metadata

    return complete_states_metadata(
        from_interop(normalized, profile=conversion_profile)
    )


def _resolve_read():
    """Lazily import and return a generic NMR reader dispatching by file type."""
    from ._csdf import read_csdf

    def read(*paths, **kwargs):
        """Read NMR data with a native reader or explicit interop routing.

        Parameters
        ----------
        *paths : str or path-like
            NMR data paths. The CSDF and interop protocols take exactly one path.
        protocol : {"topspin", "agilent", "jeol", "simpson", "csdf", "interop"}, optional
            Select a reader explicitly. By default, select from the first
            path and use TopSpin when no other format is recognized.
        **kwargs : keyword parameters, optional
            Options for the selected reader. See the format-specific reader
            for its parameters and Other Parameters for interop options.

        Returns
        -------
        NDDataset or ScpObjectList of NDDataset
            The imported dataset or datasets.

        Other Parameters
        ----------------
        profile : str, optional
            Provider format profile for ``protocol="interop"``.
        read_options : dict, optional
            Options for the provider's reader with ``protocol="interop"``.
        normalize_options : dict, optional
            Options for provider normalization with ``protocol="interop"``.
        conversion_profile : str, optional
            Explicit interpretation for ``from_interop()`` with
            ``protocol="interop"``.

        See Also
        --------
        read_topspin : Read Bruker TopSpin data.
        read_agilent : Read Agilent or Varian data.
        read_jeol : Read JEOL JDF data.
        read_simpson : Read SIMPSON data.
        """
        protocol = kwargs.get("protocol")
        if (
            protocol is None
            and len(paths) == 1
            and isinstance(paths[0], (str, PathLike))
            and Path(paths[0]).suffix.lower() == ".scp"
            and not Path(paths[0]).is_dir()
        ):
            import spectrochempy as scp

            from .readers._metadata import complete_states_metadata

            return complete_states_metadata(scp.read(paths[0], **kwargs))
        if protocol == "csdf" or (
            protocol is None
            and paths
            and isinstance(paths[0], (str, PathLike))
            and Path(paths[0]).suffix.lower() == ".csdf"
        ):
            if len(paths) != 1:
                raise TypeError("CSDF reading requires exactly one path")
            kwargs.pop("protocol", None)
            return read_csdf(paths[0], **kwargs)
        from .readers.read_agilent import read_agilent
        from .readers.read_jeol import read_jeol
        from .readers.read_simpson import read_simpson
        from .readers.read_topspin import read_topspin

        if protocol == "interop":
            if len(paths) != 1:
                raise TypeError("interop reading requires exactly one path")
            kwargs.pop("protocol")
            return _read_interop(paths[0], **kwargs)
        if protocol == "agilent":
            return read_agilent(*paths, **kwargs)
        if protocol == "topspin":
            return read_topspin(*paths, **kwargs)
        if protocol == "jeol":
            return read_jeol(*paths, **kwargs)
        if protocol == "simpson":
            return read_simpson(*paths, **kwargs)

        # Auto-detect from the first path when no protocol is given.
        if paths:
            first = paths[0]
            try:
                path = Path(first)
                if path.is_dir():
                    if (path / "fid").exists() and (path / "procpar").exists():
                        return read_agilent(*paths, **kwargs)
                    return read_topspin(*paths, **kwargs)
                # SIMPSON files use .spe/.fid/.in extensions
                if path.suffix.lower() in {".spe", ".fid", ".in"}:
                    return read_simpson(*paths, **kwargs)
                # JEOL files have .jdf extension
                if path.suffix.lower() == ".jdf":
                    return read_jeol(*paths, **kwargs)
                if (
                    path.name == "fid"
                    and path.parent.exists()
                    and (path.parent / "procpar").exists()
                ):
                    return read_agilent(*paths, **kwargs)
            except (TypeError, ValueError):
                pass

        # Default to TopSpin for backward compatibility.
        return read_topspin(*paths, **kwargs)

    return read


def _resolve_set_nmr_context():
    """Lazily import and return the NMR unit-context setup function."""
    from .units import set_nmr_context  # noqa: PLC0415

    return set_nmr_context


def _coord_has_larmor(obj) -> bool:
    """Return whether an object should use the NMR unit context."""
    implements = getattr(obj, "_implements", None)
    return (
        callable(implements)
        and implements("Coord")
        and bool(_coord_larmor_argument(obj))
    )


def _coord_larmor_argument(obj):
    """Extract the Larmor frequency for the NMR unit-context setup function."""
    return (
        obj.meta.get("reference_frequency")
        or obj.meta.get("acquisition_frequency")
        or obj.meta.get("larmor")
    )


def _nmr_coord_reversed(coord) -> bool | None:
    """Return True if the Coord has ppm units (NMR axis reversal)."""
    if coord.units == "ppm":
        return True
    return None


def _nmr_concat_extract_metadata(datasets):
    """Extract row coordinates from varying legacy TopSpin parameters."""
    import numpy as np  # noqa: PLC0415

    if len(datasets) < 2 or any(
        dataset.origin != "topspin"
        or dataset.dims != ["y", "x"]
        or dataset.shape[0] != 1
        for dataset in datasets
    ):
        return None

    metacoords = {}
    for key in datasets[0].meta:
        if key in {"file_size", "pprog", "phc0", "phc1", "nsold"}:
            continue
        per_dimension = [dataset.meta.get(key) for dataset in datasets]
        if not all(isinstance(value, list) and value for value in per_dimension):
            continue

        values = [value[-1] for value in per_dimension]
        units = getattr(values[0], "units", None)
        if any(getattr(value, "units", None) != units for value in values):
            continue
        try:
            rows = np.asarray([getattr(value, "magnitude", value) for value in values])
        except ValueError:
            continue
        if rows.dtype.kind not in "biuf" or rows.ndim not in (1, 2):
            continue

        name = "timestamp" if key == "date" else key
        if rows.ndim == 1 or rows.shape[1] == 1:
            column = rows.reshape(-1)
            if np.any(column != column[0]):
                metacoords[name] = (column, units)
        else:
            for index, column in enumerate(rows.T):
                if np.any(column != column[0]):
                    metacoords[f"{key}{index}"] = (column, units)
    return metacoords


def _nmr_concat_postprocess(out, datasets, **kwargs):
    """Preserve TopSpin channels and attach acquisition-series coordinates."""
    from spectrochempy.core.dataset.coord import Coord  # noqa: PLC0415
    from spectrochempy.core.dataset.coordset import CoordSet  # noqa: PLC0415
    from spectrochempy.utils.exceptions import DimensionsCompatibilityError  # noqa: PLC0415

    first = datasets[0]
    if first.origin == "topspin" and "c" in first.dims:
        axis = first.dims.index("c")
        if out.shape[axis] != first.shape[axis]:
            raise DimensionsCompatibilityError(
                "Cannot concatenate TopSpin datasets along the NMR channel axis."
            )

    metacoords = kwargs.get("metacoords", {})
    if metacoords and out.shape[0] == len(datasets):
        out.y = CoordSet(
            [
                Coord(values, units=units, title=key)
                for key, (values, units) in metacoords.items()
            ]
        )
    return out


_VALID_TOPSPIN_FILENAMES = {
    "fid",
    "ser",
    "1r",
    "1i",
    "2rr",
    "2ri",
    "2ir",
    "2ii",
    "3rrr",
}


_VALID_AGILENT_FILENAMES = {"fid"}


_VALID_JEOL_EXTENSIONS = {".jdf"}


def _is_jeol_protocol(**kwargs) -> bool:
    protocol = kwargs.get("protocol")
    if protocol is None:
        return False
    if isinstance(protocol, str):
        protocol = [protocol]
    return "jeol" in protocol


def _infer_jeol_filetype_key(filename, **kwargs):
    """Return the JEOL filetype key for .jdf files."""
    if filename.suffix.lower() == ".jdf":
        return ".jeol"
    return None


_VALID_SIMPSON_EXTENSIONS = {".spe", ".fid", ".in"}


def _is_simpson_protocol(**kwargs) -> bool:
    protocol = kwargs.get("protocol")
    if protocol is None:
        return False
    if isinstance(protocol, str):
        protocol = [protocol]
    return "simpson" in protocol


def _infer_simpson_filetype_key(filename, **kwargs):
    """Return the SIMPSON filetype key for .spe/.fid/.in files."""
    if filename.suffix.lower() in _VALID_SIMPSON_EXTENSIONS:
        return ".simpson"
    return None


def _is_agilent_protocol(**kwargs) -> bool:
    protocol = kwargs.get("protocol")
    if protocol is None:
        return False
    if isinstance(protocol, str):
        protocol = [protocol]
    return "agilent" in protocol


def _resolve_agilent_directory_target(filename, **kwargs):
    """Resolve an Agilent experiment directory to the fid file."""
    if not _is_agilent_protocol(**kwargs):
        return None
    if filename.name in _VALID_AGILENT_FILENAMES:
        return None

    fid_path = filename / "fid"
    procpar_path = filename / "procpar"
    if fid_path.exists() and procpar_path.exists():
        return [fid_path]
    return None


def _infer_agilent_filetype_key(filename, **kwargs):
    """Return the Agilent filetype key for fid/procpar file pairs."""
    if filename.name == "fid" and filename.parent.exists():
        procpar = filename.parent / "procpar"
        if procpar.exists():
            return ".agilent"
    return None


def _ensure_agilent_filetype_registered() -> None:
    """Register the plugin-owned Agilent key in the legacy importer registry."""
    from spectrochempy.core.readers.filetypes import registry  # noqa: PLC0415

    known = {name for name, _description in registry.filetypes}
    if "agilent" not in known:
        registry.register_filetype(
            "agilent",
            "Agilent/Varian NMR fid and procpar files",
        )


def _is_topspin_protocol(**kwargs) -> bool:
    protocol = kwargs.get("protocol")
    if protocol is None:
        return False
    if isinstance(protocol, str):
        protocol = [protocol]
    return "topspin" in protocol


def _resolve_topspin_directory_target(filename, **kwargs):
    """Resolve a TopSpin experiment directory to concrete data files."""
    if not _is_topspin_protocol(**kwargs):
        return None
    if filename.name in _VALID_TOPSPIN_FILENAMES:
        return None
    raw_states = (
        kwargs.get("phase_cycle") is not None
        or kwargs.get("indirect_dwell") is not None
        or kwargs.get("use_tdeff", False)
    )

    if (
        kwargs.get("expno") is None
        and not kwargs.get("iterdir", False)
        and kwargs.get("glob") is None
        and ((filename / "acqus").is_file() or (filename / "acqu").is_file())
    ):
        procno = None if raw_states else kwargs.get("procno")
        if procno is not None or kwargs.get("processed", False):
            processed = filename / "pdata" / str(procno if procno is not None else 1)
            candidates = (processed / name for name in ("3rrr", "2rr", "1r"))
        else:
            candidates = (filename / name for name in ("ser", "fid"))
        target = next((path for path in candidates if path.is_file()), None)
        if target is not None:
            return [target]

    if kwargs.get("iterdir", False) or kwargs.get("glob") is not None:
        glob = kwargs.get("glob")
        if glob:
            files_ = list(filename.glob(glob))
        elif not kwargs.get("processed", False):
            files_ = list(filename.glob("**/ser"))
            files_.extend(filename.glob("**/fid"))
        else:
            files_ = list(filename.glob("**/1r"))
            files_.extend(filename.glob("**/2rr"))
            files_.extend(filename.glob("**/3rrr"))
    else:
        expno = kwargs.get("expno")
        procno = None if raw_states else kwargs.get("procno")

        if expno is None:
            expnos = sorted(filename.glob("[0-9]*"))
            if expnos:
                expno = expnos[0]
            elif filename.is_dir():
                # No numeric experiment directories at this level.
                # Look for dataset directories containing numeric experiment
                # subdirectories with Bruker data files.
                candidates = []
                for subdir in sorted(filename.iterdir()):
                    if not subdir.is_dir():
                        continue
                    sub_expnos = sorted(subdir.glob("[0-9]*"))
                    for sub_expno in sub_expnos:
                        if (sub_expno / "fid").exists() or (sub_expno / "ser").exists():
                            candidates.append(sub_expno)
                if candidates:
                    # Return the list of all experiment directories found.
                    # The caller will iterate over them.
                    files_ = []
                    for cand in candidates:
                        if (cand / "ser").exists():
                            files_.append(cand / "ser")
                        else:
                            files_.append(cand / "fid")
                    return [
                        item for item in files_ if item.name in _VALID_TOPSPIN_FILENAMES
                    ]
                # Last resort: try "1" for backward compatibility
                # (a remote download may still supply it).
                expno = 1
            else:
                # Directory does not exist locally; try "1" for remote fetch.
                expno = 1

        if procno is None:
            f = filename / str(expno)
            files_ = [f / "ser"] if (f / "ser").exists() else [f / "fid"]
        else:
            f = filename / str(expno) / "pdata" / str(procno)
            if (f / "3rrr").exists():
                files_ = [f / "3rrr"]
            elif (f / "2rr").exists():
                files_ = [f / "2rr"]
            else:
                files_ = [f / "1r"]

    return [item for item in files_ if item.name in _VALID_TOPSPIN_FILENAMES]


def _infer_topspin_filetype_key(filename, **kwargs):
    """Return the TopSpin filetype key for extensionless Bruker data files."""
    if filename.name in _VALID_TOPSPIN_FILENAMES:
        return ".topspin"
    return None


def _infer_nmr_filetype_key(filename, **kwargs):
    """Return the filetype key for NMR data files."""
    # Check SIMPSON first: .spe/.fid/.in files are SIMPSON.
    simpson_key = _infer_simpson_filetype_key(filename, **kwargs)
    if simpson_key is not None:
        return simpson_key
    # Check JEOL: .jdf files are JEOL.
    jeol_key = _infer_jeol_filetype_key(filename, **kwargs)
    if jeol_key is not None:
        return jeol_key
    # Check Agilent first: a fid with a sibling procpar is Agilent, not TopSpin.
    return _infer_agilent_filetype_key(
        filename, **kwargs
    ) or _infer_topspin_filetype_key(filename, **kwargs)


def _resolve_nmr_directory_target(filename, **kwargs):
    """Resolve an NMR experiment directory to concrete data files."""
    return _resolve_topspin_directory_target(
        filename, **kwargs
    ) or _resolve_agilent_directory_target(filename, **kwargs)


def _topspin_remote_download_target(path, **kwargs):
    """Download the TopSpin experiment directory for component data files."""
    if not _is_topspin_protocol(**kwargs):
        return None
    match = re.match(r"(.*)(/pdata/\d+/\d+[ri]{1,3}|ser|fid)", str(path))
    if match is None:
        return None
    return match[1]


def _ensure_topspin_filetype_registered() -> None:
    """Register the plugin-owned TopSpin key in the legacy importer registry."""
    from spectrochempy.core.readers.filetypes import registry  # noqa: PLC0415

    known = {name for name, _description in registry.filetypes}
    if "topspin" not in known:
        registry.register_filetype(
            "topspin",
            "Bruker TOPSPIN fid, series, or processed data files",
        )


class NMRPlugin(SpectroChemPyPlugin):
    """NMR plugin, providing Bruker TopSpin, Agilent/Varian, JEOL, and SIMPSON readers."""

    name = "nmr"
    version = __version__
    description = "NMR readers and tools for SpectroChemPy"
    spectrochempy_min_version = "1.1.0"
    PLUGIN_API_VERSION = CORE_PLUGIN_API_VERSION
    capabilities = [PluginCapability.READER]
    # NOTE: ``simpson`` is intentionally absent from ``io_namespaces`` because
    # ``scp.simpson`` is the public numerical-integration function of the core
    # (see spectrochempy.analysis.integration).  The SIMPSON reader remains
    # available through the explicit ``read_simpson`` reader registered in
    # ``register_readers`` below (``scp.read_simpson`` / ``scp.nmr.read_simpson``).
    io_namespaces = {
        "topspin": {"read": "nmr.read_topspin"},
        "agilent": {"read": "nmr.read_agilent"},
        "jeol": {"read": "nmr.read_jeol"},
    }

    def register_readers(self) -> list[dict]:
        """Declare the TopSpin, Agilent, JEOL, and SIMPSON file readers."""
        _ensure_topspin_filetype_registered()
        _ensure_agilent_filetype_registered()
        _ensure_jeol_filetype_registered()
        _ensure_simpson_filetype_registered()
        return [
            {
                "name": "topspin",
                "func": lazy_proxy(
                    _resolve_read_topspin, name="spectrochempy.nmr.read_topspin"
                ),
                "description": "Bruker TOPSPIN fid, series, or processed data",
                "extensions": [
                    ".fid",
                    ".ser",
                    "1r",
                    "1i",
                    "2rr",
                    "2ri",
                    "3rrr",
                    "3rri",
                ],
            },
            {
                "name": "agilent",
                "func": lazy_proxy(
                    _resolve_read_agilent, name="spectrochempy.nmr.read_agilent"
                ),
                "description": "Agilent/Varian NMR fid and procpar files",
                "extensions": ["fid"],
            },
            {
                "name": "jeol",
                "func": lazy_proxy(
                    _resolve_read_jeol, name="spectrochempy.nmr.read_jeol"
                ),
                "description": "JEOL JDF NMR data files",
                "extensions": [".jdf"],
            },
            {
                "name": "simpson",
                "func": lazy_proxy(
                    _resolve_read_simpson, name="spectrochempy.nmr.read_simpson"
                ),
                "description": "SIMPSON NMR simulation data files",
                "extensions": [".spe", ".fid", ".in"],
            },
        ]

    def register_unit_contexts(self) -> list[dict]:
        """Declare the NMR ppm/frequency Pint context."""
        return [
            {
                "name": "nmr",
                "func": lazy_proxy(
                    _resolve_set_nmr_context,
                    name="spectrochempy.nmr.set_nmr_context",
                ),
                "predicate": _coord_has_larmor,
                "argument_extractor": _coord_larmor_argument,
                "description": "NMR ppm/frequency conversion context",
            },
        ]

    def register_handlers(self) -> dict[str, Callable]:
        """Register handler overrides for core extension points."""
        from .import_identity import _measurement_identity
        from .processing.fft_encodings import _fft_encoding_handler  # noqa: PLC0415
        from .processing.fft_postprocess import _install_legacy_fft_spacing
        from .processing.fft_postprocess import _fft_postprocess_result  # noqa: PLC0415
        from .processing.fft_validation import _fft_validate_input  # noqa: PLC0415

        _install_legacy_fft_spacing()
        return {
            "coord.reversed": _nmr_coord_reversed,
            "concatenate.extract_metadata": _nmr_concat_extract_metadata,
            "concatenate.postprocess": _nmr_concat_postprocess,
            "fft.encoding": _fft_encoding_handler,
            "fft.validate_input": _fft_validate_input,
            "fft.postprocess_result": _fft_postprocess_result,
            "importer.measurement_identity": _measurement_identity,
            "importer.infer_filetype_key": _infer_nmr_filetype_key,
            "importer.remote_download_target": _topspin_remote_download_target,
            "importer.resolve_directory_target": _resolve_nmr_directory_target,
        }


# ------------------------------------------------------------------
# Lazy module-level access for public API
# ------------------------------------------------------------------


def __getattr__(name: str):
    if name in __dir__() and name not in {
        "read_topspin",
        "read_agilent",
        "read_jeol",
        "read_simpson",
        "read_csdf",
        "write_csdf",
    }:
        _check_nmrglue_installation()
    if name in {"pulsar", "czjzek", "czjzek_library", "mqmas_inversion"}:
        return import_module(f".{name}", __name__)
    if name == "CentralTransitionModel":
        from .fitting import CentralTransitionModel

        return CentralTransitionModel
    if name in {"CzjzekFitResult", "CzjzekFitStage", "fit_czjzek"}:
        from . import czjzek_fit

        return getattr(czjzek_fit, name)
    if name == "CzjzekRFLibrary":
        from .czjzek_library import CzjzekRFLibrary

        return CzjzekRFLibrary
    if name in {"CzjzekDistribution", "CzjzekSamples", "simulate_czjzek"}:
        from . import czjzek

        return getattr(czjzek, name)
    if name == "read_topspin":
        return _resolve_read_topspin()
    if name == "read_agilent":
        return _resolve_read_agilent()
    if name == "read_jeol":
        return _resolve_read_jeol()
    if name == "read_simpson":
        return _resolve_read_simpson()
    if name == "read_csdf":
        from ._csdf import read_csdf

        return read_csdf
    if name == "write_csdf":
        from ._csdf import write_csdf

        return write_csdf
    if name == "write_jcamp":
        from .jcamp import write_jcamp

        return write_jcamp
    if name == "read":
        return _resolve_read()
    if name == "set_nmr_context":
        from .units import set_nmr_context  # noqa: PLC0415

        return set_nmr_context
    if name in {"Diffusion", "DiffusionFit", "DOSYResult"}:
        from . import diffusion

        return getattr(diffusion, name)
    if name == "Experiment":
        from .experiment import Experiment  # noqa: PLC0415

        return Experiment
    if name == "process_jeol_cosy_magnitude":
        from .processing.jeol_cosy import process_jeol_cosy_magnitude

        return process_jeol_cosy_magnitude
    if name == "from_interop":
        from .interop import from_interop  # noqa: PLC0415

        return from_interop
    if name in {"lorentzian", "gaussian", "voigt", "pseudovoigt"}:
        from . import profiles

        return getattr(profiles, name)
    if name in {"apk", "autophase"}:
        from .processing.autophase import autophase

        return autophase
    if name == "reference_interop_1d":
        from .processing.interop_reference import reference_interop_1d

        return reference_interop_1d
    if name == "reference_agilent_1d":
        from .processing.agilent_reference import reference_agilent_1d

        return reference_agilent_1d
    if name == "Isotope":
        from .isotopes import Isotope

        return Isotope
    if name == "read_stmas":
        from .readers.stmas import read_stmas

        return read_stmas
    if name == "read_multiplex_spam":
        from .readers.multiplex_spam import read_multiplex_spam

        return read_multiplex_spam
    if name == "read_agilent_interop":
        from .readers.read_agilent_interop import read_agilent_interop  # noqa: PLC0415

        return read_agilent_interop
    msg = f"module {__name__!r} has no attribute {name!r}"
    raise AttributeError(msg)


def __dir__() -> list[str]:
    return [
        "NMRPlugin",
        "Experiment",
        "Diffusion",
        "DiffusionFit",
        "DOSYResult",
        "Isotope",
        "pulsar",
        "CentralTransitionModel",
        "mqmas_inversion",
        "czjzek",
        "CzjzekDistribution",
        "CzjzekFitResult",
        "CzjzekFitStage",
        "CzjzekRFLibrary",
        "CzjzekSamples",
        "simulate_czjzek",
        "fit_czjzek",
        "apk",
        "autophase",
        "lorentzian",
        "gaussian",
        "voigt",
        "pseudovoigt",
        "process_jeol_cosy_magnitude",
        "from_interop",
        "reference_agilent_1d",
        "reference_interop_1d",
        "read_agilent_interop",
        "read_multiplex_spam",
        "read_stmas",
        "read",
        "write_jcamp",
        "read_topspin",
        "read_agilent",
        "read_jeol",
        "read_simpson",
        "read_csdf",
        "write_csdf",
        "set_nmr_context",
    ]
