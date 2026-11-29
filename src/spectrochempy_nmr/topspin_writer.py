"""Optional Bruker-SDK writer for a new synthetic processed 1D dataset."""

import hashlib
import importlib.metadata
import re
from pathlib import Path

import numpy as np

from spectrochempy_nmr.pulsar_fit import (
    read_saved_1d,
    validate_settings,
    validate_spectrum,
)


def write_processed_synthetic(spectrum, *, root, name, settings):
    """Create a new TopSpin experiment and write its processed ``1r`` spectrum.

    This uses the Bruker SDK's native ``new`` command and direct-I/O processed
    vector writer. It never edits or reuses the currently selected experiment.
    ``root`` must be an existing directory and ``root/name`` must not exist.
    """
    try:
        from bruker.api.topspin import PROCDATA, Topspin
    except ImportError as exc:
        raise RuntimeError(
            "Install the optional Bruker Python API to write TopSpin data"
        ) from exc

    validate_settings(settings)
    x, y = validate_spectrum(spectrum)
    if str(spectrum.x.units) != "Hz":
        raise ValueError("Synthetic writer requires explicit frequency offsets in Hz")
    if not isinstance(name, str) or not re.fullmatch(
        r"[A-Za-z0-9][A-Za-z0-9_-]{0,63}", name
    ):
        raise ValueError("Dataset name must be a simple 1-64 character TopSpin name")
    root = Path(root).expanduser().resolve(strict=True)
    if not root.is_dir():
        raise ValueError("TopSpin output root must be an existing directory")
    if "|" in str(root):
        raise ValueError("TopSpin output path cannot contain the command separator '|'")
    dataset_root = root / name
    if dataset_root.exists():
        raise FileExistsError(
            f"Refusing to overwrite existing TopSpin dataset: {dataset_root}"
        )
    step = np.diff(x)
    if not np.isfinite(step).all() or not np.allclose(step, step[0], rtol=1e-8, atol=0):
        raise ValueError("TopSpin processed output requires a uniformly spaced axis")
    if step[0] == 0:
        raise ValueError("TopSpin processed output axis has zero spacing")

    # Bruker processed data are stored from high to low ppm. Map this explicitly;
    # never change or reorder the input object itself.
    if step[0] > 0:
        output_hz = x[::-1].copy()
        output_data = y[::-1].copy()
    else:
        output_hz = x.copy()
        output_data = y.copy()
    reference_mhz = float(settings["reference_mhz"])
    offset_ppm = float(settings["reference_ppm"]) + output_hz[0] / reference_mhz
    si = int(output_data.size)
    step_hz = abs(float(step[0]))
    sw_p_hz = step_hz * si
    sweep_ppm = sw_p_hz / reference_mhz
    larmor_mhz = float(settings["larmor_hz"]) / 1e6
    nucleus = settings["nucleus"]

    top = Topspin()
    provider = top.getDataProvider()
    previous = provider.getCurrentDatasetIdentifier()
    if previous:
        source_experiment = Path(previous).resolve().parent.parent
        resolved_target = dataset_root.resolve()
        if (
            resolved_target == source_experiment
            or source_experiment in resolved_target.parents
            or resolved_target in source_experiment.parents
        ):
            raise ValueError(
                "TopSpin output must be separate from the selected experiment"
            )
    try:
        created = provider.createNMRData(str(root), name, expno=1, procno=1)
        if created is None:
            raise RuntimeError("Bruker API could not create the new TopSpin dataset")
        identifier = created.getIdentifier()
        pdata = Path(identifier).resolve()
        created_experiment = pdata.parent.parent
        if created_experiment != dataset_root.resolve() / "1":
            raise RuntimeError(
                "Bruker API created the dataset outside the requested root"
            )
        direct = provider.getNMRData(identifier, directIO=True)
        if direct is None or direct.getProcDim() != 1:
            raise RuntimeError("New TopSpin dataset is not a writable 1D pdata")

        # TopSpin's processed coordinate increment is SW_p / (SF * SI) ppm.
        # Choose SW_p so the saved point coordinates equal the explicitly
        # referenced synthetic frequency grid, including its bin spacing.
        parameters = {
            "status SI": si,
            "status SW_p": sw_p_hz,
            "status SW": sweep_ppm,
            "status SF": reference_mhz,
            "status OFFSET": offset_ppm,
            # The API wraps string-valued JCAMP parameters in angle brackets.
            "status AXNUC": nucleus,
            "status PPARMOD": 0,
            "status FT_mod": 6,
        }
        for key, value in parameters.items():
            direct.setPar(key, value)
        direct.setDataVector(PROCDATA, output_data)

        # Persist the synthetic acquisition/reference fields in the JCAMP
        # files of the newly created dataset. The Bruker API's parameter setter
        # writes the working parameter context, which is not the saved acqus/
        # procs file used by other readers. This never touches a source dataset.
        processing_parameters = {
            "SI": si,
            "SW_p": sw_p_hz,
            "SF": reference_mhz,
            "OFFSET": offset_ppm,
            "AXNUC": f"<{nucleus}>",
            "PPARMOD": 0,
            "FT_mod": 6,
            "SPECTYP": "<UNDEFINED>",
        }
        for key in ("NC_proc", "DTYPP", "BYTORDP", "YMAX_p", "YMIN_p"):
            processing_parameters[key] = _read_jcamp_scalar(pdata / "procs", key)
        acquisition_parameters = {
            "NUC1": f"<{nucleus}>",
            "SFO1": larmor_mhz,
            "BF1": larmor_mhz,
            "O1": 0,
            "RG": 1,
            "NS": 1,
            "SW_h": sw_p_hz,
            "SW": sw_p_hz / larmor_mhz,
            "MASR": settings["spinning_hz"],
            "PARMODE": 0,
        }
        _replace_jcamp_parameters(pdata / "procs", processing_parameters)
        if (pdata / "proc").is_file():
            _replace_jcamp_parameters(pdata / "proc", processing_parameters)
        experiment = pdata.parent.parent
        for filename in ("acqus", "acqu"):
            parameter_file = experiment / filename
            if parameter_file.is_file():
                _replace_jcamp_parameters(parameter_file, acquisition_parameters)
        title = pdata / "title"
        title.write_text(
            "Synthetic PULSAR quadrupolar central-transition MAS spectrum; "
            "finite rectangular pulse, broadening and seeded noise. "
            "No raw experimental FID.\n"
        )

        data_path = pdata / "1r"
        procs_path = pdata / "procs"
        if not data_path.is_file() or not procs_path.is_file():
            raise RuntimeError("Bruker API returned without creating 1r and procs")

        # Verify the artifact through the public SpectroChemPy reader before
        # reporting success. This catches missing Bruker scaling/axis metadata.
        roundtrip, read_provenance = read_saved_1d(pdata)
        rx = np.asarray(roundtrip.x.data, dtype=float)
        ry = np.asarray(roundtrip.data, dtype=float)
        expected_ppm = float(settings["reference_ppm"]) + output_hz / reference_mhz
        if rx.size != si or ry.size != si:
            raise RuntimeError("TopSpin round-trip changed the processed point count")
        if not roundtrip.meta.nuc1 or roundtrip.meta.nuc1[-1] != nucleus:
            raise RuntimeError(
                "TopSpin round-trip nucleus differs from the synthetic model"
            )
        saved_offset = float(_read_jcamp_scalar(procs_path, "OFFSET"))
        saved_swp = float(_read_jcamp_scalar(procs_path, "SW_p"))
        saved_sf = float(_read_jcamp_scalar(procs_path, "SF"))
        serialized_ppm = saved_offset - np.arange(si) * saved_swp / (saved_sf * si)
        if not np.allclose(serialized_ppm, expected_ppm, rtol=0, atol=1e-10):
            raise RuntimeError(
                "Serialized TopSpin processing parameters do not match the synthetic axis"
            )
        # NDDataset coordinates expose display-rounded values; validate them
        # separately from the full-precision JCAMP axis equation above.
        axis_error_ppm = float(np.max(np.abs(rx - expected_ppm)))
        axis_tolerance_ppm = 1e-3
        if axis_error_ppm > axis_tolerance_ppm:
            raise RuntimeError(
                "TopSpin round-trip display axis differs from the declared reference"
            )
        if not np.allclose(ry, output_data, rtol=5e-6, atol=1e-10):
            raise RuntimeError(
                "TopSpin round-trip intensity differs after Bruker scaling"
            )

        return {
            "dataset": identifier,
            "format": "TopSpin processed 1D pdata/1r via Bruker SDK direct I/O",
            "topspin_version": str(top.getVersion()),
            "bruker_nmr_api_version": _bruker_sdk_version(),
            "points": si,
            "axis_order": "descending ppm; frequency samples explicitly reversed for TopSpin storage",
            "reference_mhz": reference_mhz,
            "larmor_mhz": larmor_mhz,
            "offset_ppm": offset_ppm,
            "SW_p_hz": sw_p_hz,
            "intensity_scale": "Bruker direct-I/O int32 with NC_proc, reader round-trip verified",
            "roundtrip_axis_max_error_ppm": axis_error_ppm,
            "roundtrip_axis_display_tolerance_ppm": axis_tolerance_ppm,
            "sha256": {
                "1r": hashlib.sha256(data_path.read_bytes()).hexdigest(),
                "procs": hashlib.sha256(procs_path.read_bytes()).hexdigest(),
                **{
                    filename: hashlib.sha256(
                        (experiment / filename).read_bytes()
                    ).hexdigest()
                    for filename in ("acqus", "acqu")
                    if (experiment / filename).is_file()
                },
            },
            "reader_provenance": read_provenance,
            "roundtrip": "scp.nmr.read(proc_axis=True).real; axis and intensity verified",
        }
    finally:
        if previous:
            top.getDisplay().show(str(previous), newWindow=False)


def _replace_jcamp_parameters(path, parameters):
    """Replace named scalar fields in a newly created Bruker JCAMP file."""
    path = Path(path)
    text = path.read_text()
    for key, value in parameters.items():
        pattern = re.compile(rf"^##\${re.escape(key)}=.*$", re.MULTILINE)
        matches = list(pattern.finditer(text))
        if len(matches) != 1:
            raise ValueError(
                f"Expected exactly one ##${key} field in new TopSpin file {path}"
            )
        formatted = f"##${key}= {value}"
        text = pattern.sub(lambda _: formatted, text, count=1)
    path.write_text(text)


def _read_jcamp_scalar(path, key):
    """Read a single scalar parameter from a new Bruker JCAMP file."""
    pattern = re.compile(rf"^##\${re.escape(key)}=\s*([^\n]+)$", re.MULTILINE)
    matches = pattern.findall(Path(path).read_text())
    if len(matches) != 1:
        raise ValueError(f"Expected exactly one ##${key} field in {path}")
    return matches[0].strip()


def _bruker_sdk_version():
    try:
        return importlib.metadata.version("bruker-nmr-api")
    except importlib.metadata.PackageNotFoundError:
        return None
