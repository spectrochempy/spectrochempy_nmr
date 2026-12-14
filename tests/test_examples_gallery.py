# ======================================================================================
# Copyright (©) 2014-2026 Laboratoire Catalyse et Spectrochimie (LCS), Caen, France.
# CeCILL-B FREE SOFTWARE LICENSE AGREEMENT
# See full LICENSE agreement in the root directory.
# ======================================================================================
# ruff: noqa: S101, S603

"""Targeted checks for the public NMR example gallery."""

from __future__ import annotations

import os
import subprocess
import sys
import tomllib
from pathlib import Path

import pytest

import spectrochempy as scp

PLUGIN_ROOT = Path(__file__).resolve().parents[1]
MANIFEST = PLUGIN_ROOT / "examples" / "gallery.toml"
VISIBLE_EXAMPLES = [
    entry["path"]
    for entry in tomllib.loads(MANIFEST.read_text(encoding="utf-8"))["examples"]
]
JEOL_DATA = {
    "plot_read_jeol_1d": "epicatechin_1h.jdf",
    "plot_read_jeol_processed_2d": "epicatechin_cosy.jdx",
    "plot_qf_2d": "epicatechin_cosy.jdf",
}


def _has_nmr_example_data(example: Path) -> bool:
    if example.stem in {
        "plot_autophase_result",
        "plot_complex_profiles",
        "plot_fit_central_transition",
        "plot_simulate_central_transition",
        "plot_processing_nmr_2d",
        "plot_exchange_nmr_spectra",
        "plot_csa_static_mas",
        "plot_pypulsar_hahn",
        "plot_ideal_nitrogen_mas",
        "plot_two_sodium_sites",
        "plot_finite_pulse_excitation",
        "plot_rf_pulse_optimization",
        "plot_mqmas_pulse_optimization",
        "plot_nmr_baseline_2d",
        "plot_czjzek_library",
        "plot_mqmas_joint_inversion",
        "plot_fit_czjzek",
        "plot_pypulsar_cp_static",
        "plot_pypulsar_cp_mas",
    }:
        return True
    root = Path(scp.preferences.datadir) / "nmrdata"
    synthetic = {
        "plot_read_agilent": "agilent.fid/fid",
        "plot_read_simpson": "simpson.fid",
        "plot_read_nmrml": "signal.nmrML",
        "plot_nmr_apk2d": "simpson.fid",
    }
    if example.stem in synthetic:
        return (root / "synthetic" / synthetic[example.stem]).is_file()
    if example.stem in JEOL_DATA:
        return (root / "jeol" / JEOL_DATA[example.stem]).is_file()
    if example.stem in {"plot_read_nmrpipe_2d", "plot_analyze_cosy_2d"}:
        return (root / "nmrpipe" / "nmrpipe_2d_cosy_example.ft2").is_file()
    bruker = root / "bruker" / "tests" / "nmr"
    if example.stem == "plot_stmas":
        return (bruker / "RbNO3" / "15" / "ser").is_file()
    if example.stem == "plot_multiplex_spam":
        return (bruker / "RbNO3" / "206" / "ser").is_file()
    if example.stem == "plot_alumina_czjzek":
        return (bruker / "alumina_800C" / "12" / "pdata" / "1" / "1r").is_file()
    if example.stem == "plot_bruker_2d":
        return (bruker / "topspin_2d" / "1" / "ser").is_file()
    if example.stem == "plot_replay_mqmas_pst5":
        return (bruker / "MQMAS_27AL_PST5" / "51" / "ser").is_file()
    if example.stem == "plot_processing_cp_nmr":
        return all(
            (bruker / "CP" / str(expno) / "fid").is_file() for expno in range(80, 95)
        )
    if example.stem == "plot_processing_nmr_relax":
        return (bruker / "relax" / "100" / "ser").is_file()
    if example.stem == "plot_compare_topspin_1d":
        if not (bruker / "topspin_1d" / "1" / "pdata" / "1" / "1r").is_file():
            return False
    return (bruker / "topspin_1d" / "1" / "fid").is_file()


def test_nmr_gallery_manifest_covers_all_public_examples():
    scripts = {
        str(path.relative_to(PLUGIN_ROOT / "examples"))
        for path in (PLUGIN_ROOT / "examples").rglob("plot_*.py")
    }
    assert len(VISIBLE_EXAMPLES) == len(scripts)
    assert set(VISIBLE_EXAMPLES) == scripts


@pytest.mark.parametrize("relative_path", VISIBLE_EXAMPLES, ids=VISIBLE_EXAMPLES)
def test_public_nmr_gallery_examples_execute(relative_path, tmp_path):
    example = PLUGIN_ROOT / "examples" / relative_path
    if example.stem == "plot_complex_profiles" and not all(
        callable(getattr(scp, name, None))
        for name in ("complex_gaussian", "complex_voigt", "complex_pseudovoigt")
    ):
        pytest.skip("Core complex-profile helpers are not available")
    if not _has_nmr_example_data(example):
        pytest.skip("NMR example data not available in this environment")

    env = os.environ.copy()
    env["MPLBACKEND"] = "Agg"
    env["MPLCONFIGDIR"] = str(tmp_path / "mpl")

    result = subprocess.run(
        [sys.executable, str(example)],
        cwd=PLUGIN_ROOT,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )

    error_msg = (
        f"Example failed: {relative_path}\n"
        f"Return code: {result.returncode}\n"
        f"STDOUT:\n{result.stdout}\n"
        f"STDERR:\n{result.stderr}\n"
    )
    assert result.returncode == 0, error_msg
