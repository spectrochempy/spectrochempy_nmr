import numpy as np
import pytest

from spectrochempy import Coord
from spectrochempy import NDDataset

from spectrochempy_nmr import autophase


@pytest.fixture
def spectrum():
    x = np.arange(2048, dtype=float)
    line = 1 / (1 + 1j * (x - 800) / 9)
    rng = np.random.default_rng(111)
    noise = 0.0002 * (rng.normal(size=x.size) + 1j * rng.normal(size=x.size))
    data = (line + noise + 0.025 + x * 1.5e-5) * np.exp(1j * np.deg2rad(37))
    result = NDDataset(data, coordset=[Coord(x, units="Hz")])
    result.meta.phased = [False]
    result.meta.exptc = [1]
    result.mask = (x >= 1200) & (x <= 1250)
    return result, line


def test_autophase_keeps_complex_intermediate_and_corrects_real_baseline(spectrum):
    source, line = spectrum
    data = source.data.copy()
    exclusion = np.zeros(data.shape, dtype=bool)
    exclusion[400:450] = True
    result = autophase(
        source,
        method="dispa",
        references=[(780, 821, 1)],
        exclude=exclusion,
        baseline_options={
            "model": "polynomial",
            "include_limits": False,
            "ranges": [(0, 300), (1700, 2047)],
        },
    )

    assert result.estimate.p0 == pytest.approx(-37, abs=0.8)
    assert result.phased.data == pytest.approx(
        data * np.exp(1j * np.deg2rad(result.estimate.p0))
    )
    np.testing.assert_array_equal(source.data, data)
    assert source.meta.phased == [False]
    followup = result.phased.pk(phc0=10, rel=True, pivot=0, exptc=0)
    np.testing.assert_allclose(
        followup.data, result.phased.data * np.exp(1j * np.deg2rad(10))
    )
    for output in (result.phased, result.baseline, result.corrected):
        np.testing.assert_array_equal(output.mask, source.mask)
        np.testing.assert_array_equal(output.x.data, source.x.data)
    assert result.corrected.is_complex is False
    valid = ~source.mask
    expected_baseline = 0.025 + source.x.data[valid] * 1.5e-5
    np.testing.assert_allclose(
        result.baseline.data[valid], expected_baseline, atol=0.002
    )
    region = slice(760, 841)
    assert np.sum(result.corrected.data[region]) == pytest.approx(
        np.sum(line.real[region]), rel=0.01
    )
    entry = result.phased.history_entries[-1]
    assert entry["operation"] == "nmr.autophase"
    assert entry["parameters"]["excluded_index_ranges"] == [[400, 450], [1200, 1251]]
    assert result.corrected.history_entries[-1]["operation"] == "baseline_correction"


def test_estimate_only_and_refuse_time_domain(spectrum):
    source, _ = spectrum
    result = autophase(source, apply=False)
    assert result.estimate.success
    assert result.phased is None
    assert source.history_entries == []
    source.meta.data_domain = "time"
    with pytest.raises(ValueError, match="frequency-domain"):
        autophase(source)


def test_automatic_asls_runs_on_the_phased_real_channel(spectrum):
    source, line = spectrum
    source.meta.acquisition = {"digital_filter": {"method": "pknl"}}
    source.meta.readonly = True
    result = autophase(
        source,
        method="dispa",
        references=[(780, 821, 1)],
        baseline_options={"model": "asls", "lamb": 1e9},
    )

    assert result.corrected.meta.readonly
    assert result.corrected.meta.acquisition["digital_filter"]["method"] == "pknl"
    assert result.corrected.history_entries[-1]["operation"] == "baseline_correction"
    anchors = (source.x.data < 300) | (source.x.data > 1700)
    residual = np.linalg.norm(result.corrected.data[anchors])
    uncorrected = np.linalg.norm(result.phased.data.real[anchors])
    assert residual < 0.1 * uncorrected
    region = slice(760, 841)
    assert np.sum(result.corrected.data[region]) == pytest.approx(
        np.sum(line.real[region]), rel=0.05
    )


def test_phase_metadata_references_this_call_for_already_phased_input(spectrum):
    source, _ = spectrum
    source.meta.phased = [True]
    source.meta.pivot = [50]
    result = autophase(source, method="dispa", references=[(780, 821, 1)])

    assert result.phased.meta.pivot == [0]
    assert result.phased.meta.exptc == [0]
    np.testing.assert_allclose(result.phased.pk(phc0=0).data, source.data)
    previous = result.phased.history_entries[-1]["parameters"][
        "previous_phase_metadata"
    ]
    assert previous["pivot"] == [50]
    assert previous["exptc"] == [1]


def test_autophase_uses_the_actual_1d_dimension(spectrum):
    source, _ = spectrum
    renamed = NDDataset(
        source.data, dims=["y"], coordset=[Coord(source.x.data, units="Hz")]
    )
    result = autophase(renamed, method="dispa", references=[(780, 821, 1)])
    assert result.estimate.p0 == pytest.approx(-37, abs=0.8)
    assert result.phased.dims == ["y"]
    np.testing.assert_array_equal(result.phased.y.data, renamed.y.data)

    spatial = NDDataset(
        source.data, dims=["y"], coordset=[Coord(source.x.data, units="m")]
    )
    with pytest.raises(ValueError, match="frequency-domain"):
        autophase(spatial)


def test_dispa_reference_generator_is_recorded(spectrum):
    source, _ = spectrum
    result = autophase(source, method="dispa", references=iter([(780, 821, 1)]))
    assert result.phased.history_entries[-1]["parameters"]["references"] == [
        [780, 821, 1]
    ]


@pytest.mark.parametrize("hidden", [np.nan, -1e5])
def test_asls_is_invariant_to_masked_sample_values(spectrum, hidden):
    source, _ = spectrum
    options = {
        "method": "dispa",
        "references": [(780, 821, 1)],
        "baseline_options": {"model": "asls", "lamb": 1e9},
    }
    expected = autophase(source, **options)
    changed = source.copy()
    data = source.data.copy()
    data[source.mask] = hidden
    changed.data = data
    result = autophase(changed, **options)

    assert result.estimate == expected.estimate
    valid = ~source.mask
    assert np.isfinite(result.corrected.data[valid]).all()
    for actual, reference in (
        (result.baseline, expected.baseline),
        (result.corrected, expected.corrected),
    ):
        np.testing.assert_array_equal(actual.mask, source.mask)
        np.testing.assert_allclose(actual.data[valid], reference.data[valid])


@pytest.mark.parametrize("apply", [True, False])
def test_autophase_result_display_preserves_estimate_and_outputs(spectrum, apply):
    from dataclasses import asdict

    from IPython.core.formatters import DisplayFormatter

    source, _ = spectrum
    source_before = source.copy()
    result = autophase(source, method="dispa", references=[(780, 821, 1)], apply=apply)
    estimate_before = asdict(result.estimate)
    phased_before = result.phased.copy() if apply else None
    history_before = result.phased.history_entries if apply else None
    text = repr(result)
    html = result._repr_html_()
    mime, _ = DisplayFormatter().format(result)
    assert mime["text/html"] == html
    assert "Automatic phase correction" in html
    assert "Converged" in html and "Converged" in text
    assert "Phase at index zero (p0)" in html
    assert "Phase across the full grid (p1)" in html
    assert f"{result.estimate.p0:.6g} °" in html
    assert "Diagnostics" in html and "Outputs" in html
    assert "Score before" in html and "Score after" in html
    assert "Function evaluations" in html
    assert "PhaseEstimate(" not in text
    assert "data=" not in text
    if apply:
        assert "NDDataset — shape (2048,)" in html
        np.testing.assert_array_equal(result.phased.data, phased_before.data)
        np.testing.assert_array_equal(result.phased.mask, phased_before.mask)
        np.testing.assert_array_equal(result.phased.x.data, phased_before.x.data)
        assert result.phased.history_entries == history_before
    else:
        assert html.count("Not produced") == 3
        assert result.phased is None
    assert asdict(result.estimate) == estimate_before
    assert result.estimate.p0 != float(f"{result.estimate.p0:.6g}")
    np.testing.assert_array_equal(source.data, source_before.data)
    np.testing.assert_array_equal(source.mask, source_before.mask)
    assert source.history_entries == source_before.history_entries


def test_autophase_result_display_with_baseline_and_units(spectrum):
    source, _ = spectrum
    source.units = "V"
    result = autophase(
        source,
        method="dispa",
        references=[(780, 821, 1)],
        baseline_options={"model": "asls", "lamb": 1e9},
    )
    snapshots = [
        output.copy() for output in (result.phased, result.baseline, result.corrected)
    ]
    html = result._repr_html_()
    assert "Not produced" not in html
    assert html.count("NDDataset — shape (2048,), V") == 3
    assert "Real baseline (baseline)" in html
    assert "Corrected real spectrum (corrected)" in html
    for output, before in zip(
        (result.phased, result.baseline, result.corrected), snapshots
    ):
        np.testing.assert_array_equal(output.data, before.data)
        np.testing.assert_array_equal(output.mask, before.mask)
        assert output.units == before.units
        assert output.history_entries == before.history_entries


def test_autophase_result_failed_solver_and_html_escaping(spectrum, monkeypatch):
    from dataclasses import fields
    from importlib import import_module
    from types import SimpleNamespace

    from nmrglue.process import proc_autophase

    module = import_module("spectrochempy_nmr.processing.autophase")
    estimate = SimpleNamespace(
        p0=12.3456789012345,
        p1=-4.5,
        success=False,
        message='<script>alert("failed")</script> & no convergence',
        score_before=float("inf"),
        score_after=float("nan"),
        nfev=3,
    )
    monkeypatch.setattr(proc_autophase, "estimate_phase", lambda *a, **k: estimate)
    source, _ = spectrum
    result = autophase(source)
    assert result.estimate is estimate
    assert [field.name for field in fields(result)] == [
        "estimate",
        "phased",
        "baseline",
        "corrected",
    ]
    html = result._repr_html_()
    assert "Did not converge" in html and "Did not converge" in str(result)
    assert html.count("Not produced") == 3
    assert "<script>" not in html
    assert "&lt;script&gt;" in html and "&amp;" in html
    assert "inf" in html and "nan" in html
    assert result.estimate.p0 == 12.3456789012345
    assert isinstance(result, module.AutoPhaseResult)
