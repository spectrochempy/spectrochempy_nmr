"""Stacking TopSpin traces retains aligned numeric acquisition coordinates."""

import numpy as np
import pytest
import spectrochempy as scp
from spectrochempy.utils.exceptions import DimensionsCompatibilityError


def test_stack_topspin_with_structured_metadata():
    fids = []
    for index, contact in enumerate([100, 100, 300, 100]):
        fid = scp.NDDataset(
            [1 + 2j, index - 3j, 4j],
            coordset=[scp.Coord([0, 1, 2], units="us")],
            units="V",
            origin="topspin",
        )
        fid.meta.acquisition = {"scan_counts": {"completed": index + 1}}
        fid.meta.diagnostics = ()
        fid.meta.p = [scp.Quantity([10, contact], "us")]
        fid.meta.ns = [index + 1]
        if index != 2:
            fid.meta.incomplete = [index]
        fids.append(fid)

    fids[1][0] = scp.MASKED
    stacked = scp.stack(fids)

    assert stacked.shape == (4, 3)
    np.testing.assert_array_equal(stacked.data, [fid.data for fid in fids])
    np.testing.assert_array_equal(
        stacked.mask,
        [[False] * 3, [True, False, False], [False] * 3, [False] * 3],
    )
    assert stacked.units == fids[0].units
    assert stacked.x == fids[0].x
    assert stacked.origin == "topspin"
    coords = {coord.title: coord for coord in stacked.y.coords}
    assert set(coords) == {"ns", "p1"}
    assert coords["p1"].units == scp.ur.us
    np.testing.assert_array_equal(coords["p1"].data, [100, 100, 300, 100])
    np.testing.assert_array_equal(coords["ns"].data, [1, 2, 3, 4])
    assert fids[1].meta.acquisition["scan_counts"]["completed"] == 2


def test_concatenate_keeps_topspin_channels_separate():
    spectrum = scp.NDDataset(
        np.ones((2, 3, 4), dtype=complex), dims=["c", "y", "x"], origin="topspin"
    )
    spectrum.meta.acquisition = {"encoding": "States"}

    with pytest.raises(DimensionsCompatibilityError, match="NMR channel axis"):
        scp.concatenate(spectrum, spectrum, axis=0)

    joined = scp.concatenate(spectrum, spectrum, axis=1)
    assert joined.shape == (2, 6, 4)
    assert joined.dims == ["c", "y", "x"]
