"""Opt-in local native xpy3 check; preserves selection/settings and input hashes.

Run with an environment containing the Bruker SDK and this worktree's deps.
Evidence goes to a NEW persistent directory, never inside a source experiment.
This checks a real selected 1D read and a SEPARATE synthetic fit, not an
experimental quadrupolar fit. No packages are installed by this tool.
"""

import argparse
import hashlib
import json
import re
import shutil
from pathlib import Path


def hashes(directory):
    """Hash all files without changing a source dataset."""
    return {
        str(p.relative_to(directory)): hashlib.sha256(p.read_bytes()).hexdigest()
        for p in directory.rglob("*")
        if p.is_file()
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--run", action="store_true", help="Explicitly authorize live TopSpin commands"
    )
    parser.add_argument(
        "--python", required=True, help="Existing xpy3 interpreter, no installation"
    )
    parser.add_argument(
        "--evidence", type=Path, required=True, help="New persistent output directory"
    )
    parser.add_argument(
        "--write-topspin",
        action="store_true",
        help="Explicitly create a new synthetic TopSpin dataset and verify its reread",
    )
    args = parser.parse_args()
    if not args.run:
        parser.error("Live test requires --run")
    from bruker.api.topspin import Topspin

    root = args.evidence.resolve()
    checkout = Path(__file__).resolve().parents[1]
    top = Topspin()
    selected = top.getDataProvider().getCurrentDatasetIdentifier()
    if not selected:
        raise ValueError("Select a saved 1D spectrum first")
    source = Path(selected).resolve().parent.parent
    if root == source or source in root.parents:
        raise ValueError("Evidence must be outside the selected experiment")
    root.mkdir(parents=True, exist_ok=False)
    before = hashes(source)
    copy = root / "data" / source.parent.name / source.name
    shutil.copytree(source, copy)
    pdata = copy / "pdata" / Path(selected).name
    copy_before = hashes(copy)
    wrapper = root / "entry.py"
    wrapper.write_text(
        "import sys, runpy, contextlib\n"
        f"sys.path.insert(0, {str(checkout / 'src')!r})\n"
        f"with open({str(root / 'native.log')!r}, 'a') as log:\n"
        "    with contextlib.redirect_stdout(log), contextlib.redirect_stderr(log):\n"
        f"        runpy.run_path({str(checkout / 'examples/topspin/scp_nmr.py')!r}, run_name='__main__')\n"
    )
    commands = [f"xpy3 {wrapper} --current --output {root / 'read'}"]
    demo = (
        f"xpy3 {wrapper} --demo --settings "
        f"{checkout / 'examples/topspin/central_transition_finite_pulse.json'} "
        f"--output {root / 'synthetic'}"
    )
    if args.write_topspin:
        topspin_root = root / "topspin-data"
        topspin_root.mkdir()
        demo += (
            f" --write-topspin --topspin-root {topspin_root}"
            " --topspin-name PULSAR_FinitePulse_27Al"
        )
    commands.append(demo)
    # Jython is used ONLY to save/temporarily change/restore the xpy3 config.
    # The analysis itself runs in external CPython through native xpy3.
    launcher = root / "launch.py"
    launcher.write_text(
        "import json, os, traceback\n"
        "from de.bruker.nmr.mfw.root import GlobalSettings\n"
        "p = GlobalSettings.globalProp\n"
        "keys = ['PYTHON3_INTERPRETER', 'PYTHON3_SCRIPT_EXECUTED']\n"
        "old = dict((key, p.getProperty(key)) for key in keys)\n"
        "report = {'before': old, 'default_exists': os.path.exists('/opt/topspin4.5.0/python/bin/python3')}\n"
        f"with open({str(root / 'settings-before.json')!r}, 'w') as stream: json.dump(report, stream)\n"
        "try:\n"
        f"    p.setProperty('PYTHON3_INTERPRETER', {str(Path(args.python).absolute())!r})\n"
        f"    for command in {commands!r}:\n"
        "        XCMD(command, WAIT_TILL_DONE)\n"
        "except:\n"
        "    report['error'] = traceback.format_exc()\n"
        "finally:\n"
        "    for key in keys:\n"
        "        if old[key] is None: p.remove(key)\n"
        "        else: p.setProperty(key, old[key])\n"
        "    report['restored'] = all(p.getProperty(key) == old[key] for key in keys)\n"
        f"    with open({str(root / 'launcher.json')!r}, 'w') as stream:\n"
        "        json.dump(report, stream, indent=2)\n"
    )
    report = {
        "topspin": str(top.getVersion()),
        "selected_before": selected,
        "python": args.python,
        "commands": commands,
        "source_sha256": before,
        "copy_sha256": copy_before,
    }
    (root / "input.json").write_text(json.dumps(report, indent=2, allow_nan=False))
    try:
        top.getDisplay().show(str(pdata), newWindow=False)
        top.executeCommand(f"xpy {launcher}", wait=True)
    finally:
        top.getDisplay().show(selected, newWindow=False)
        report.update(
            {
                "selection_restored": top.getDataProvider().getCurrentDatasetIdentifier()
                == selected,
                "source_unchanged": hashes(source) == before,
                "copy_unchanged": hashes(copy) == copy_before,
            }
        )
        (root / "verification.json").write_text(
            json.dumps(report, indent=2, allow_nan=False)
        )
    assert all(
        report[k] for k in ("selection_restored", "source_unchanged", "copy_unchanged")
    )
    assert json.loads((root / "launcher.json").read_text())["restored"]
    import numpy as np

    assert json.loads((root / "synthetic/report.json").read_text())["diagnostics"][
        "success"
    ]
    synthetic_report = json.loads((root / "synthetic/report.json").read_text())
    if args.write_topspin:
        export = synthetic_report["provenance"]["topspin_export"]
        dataset = Path(export["dataset"])
        assert (dataset / "1r").is_file()
        assert (dataset / "procs").is_file()
        assert export["roundtrip"].startswith("scp.nmr.read")
        before_output_read = hashes(dataset.parent.parent)
        topspin_dataset = top.getDataProvider().getNMRData(str(dataset))
        if topspin_dataset is None:
            raise RuntimeError(
                "TopSpin data provider cannot reopen the synthetic dataset"
            )
        info = topspin_dataset.getInfo()
        if info["proc_data_dimension"] != 1:
            raise RuntimeError(
                "TopSpin data provider did not recognize 1D processed data"
            )
        if info["acquisition_nuclei"].get("direction1") != "27Al":
            raise RuntimeError(
                "TopSpin data provider reports the wrong synthetic nucleus"
            )
        from bruker.data.nmr import DATA_POINTS, PROCDATA

        points = topspin_dataset.getSpecDataPoints(component=PROCDATA)[DATA_POINTS]
        point_array = np.asarray(points, dtype=float)
        if len(point_array) != export["points"] or not np.isfinite(point_array).all():
            raise RuntimeError("TopSpin API reread returned invalid synthetic points")
        after_output_read = hashes(dataset.parent.parent)
        if before_output_read != after_output_read:
            raise RuntimeError("TopSpin API reread modified its synthetic dataset")
        report["topspin_synthetic_export"] = {
            **export,
            "api_reread": {
                "processed_dimension": info["proc_data_dimension"],
                "nucleus": info["acquisition_nuclei"].get("direction1"),
                "spectrometer_frequency_mhz": info["spectrometer_frequency"],
                "points": len(point_array),
                "files_unchanged": True,
            },
            "dataset_sha256": after_output_read,
        }

    # Independent file oracle: no plugin/nmrglue calls. Supported native check
    # is int32 Bruker pdata, NC_proc scaling, acquisition RG division.
    def par(path, key):
        match = re.search(
            r"^##\$" + re.escape(key) + r"=\s*([^\n]+)", path.read_text(), re.MULTILINE
        )
        if match is None:
            raise ValueError(f"Missing {key}")
        return float(match.group(1))

    procs = pdata / "procs"
    if par(procs, "DTYPP") != 0:
        raise ValueError("Native oracle only supports int32 pdata")
    dtype = "<i4" if par(procs, "BYTORDP") == 0 else ">i4"
    si = int(par(procs, "SI"))
    intensity = np.fromfile(pdata / "1r", dtype=dtype)[:si].astype(float)
    gain = par(copy / "acqus", "RG")
    intensity *= 2 ** par(procs, "NC_proc") / gain
    ppm = par(procs, "OFFSET") - np.arange(si) * par(procs, "SW_p") / (
        si * par(procs, "SF")
    )
    exported = np.loadtxt(root / "read/spectrum.csv", delimiter=",", skiprows=1)
    np.testing.assert_allclose(exported[:, 0], ppm, rtol=0, atol=1e-10)
    np.testing.assert_allclose(exported[:, 1], intensity, rtol=1e-12, atol=0)
    report["independent_oracle"] = {
        "points": si,
        "gain": gain,
        "max_axis_error_ppm": float(np.max(abs(exported[:, 0] - ppm))),
        "max_intensity_error": float(np.max(abs(exported[:, 1] - intensity))),
    }
    (root / "verification.json").write_text(
        json.dumps(report, indent=2, allow_nan=False)
    )
    print(root)


if __name__ == "__main__":
    main()
