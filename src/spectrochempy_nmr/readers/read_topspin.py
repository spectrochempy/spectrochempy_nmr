# ======================================================================================
# Copyright (©) 2014-2027 Laboratoire Catalyse et Spectrochimie (LCS), Caen, France.
# CeCILL-B FREE SOFTWARE LICENSE AGREEMENT
# See full LICENSE agreement in the root directory.
# ======================================================================================
"""
Bruker file (single dimension FID or two-dimensional SER) importers.

This module provides functionality to read Bruker Topspin NMR data files.

Functions
---------
- read_topspin : Main entry point for reading Bruker files

Notes
-----
Supports FID and processed data for 1D and 2D experiments only.

"""

__all__ = ["read_topspin"]

import contextlib
import re
from datetime import datetime
from numbers import Real

import numpy as np

from spectrochempy.core.dataset.coord import Coord
from spectrochempy.core.readers.importer import Importer
from spectrochempy.core.readers.importer import _importer_method
from spectrochempy.core.units import ur
from spectrochempy.utils._logging import warning_
from spectrochempy.utils.exceptions import SpectroChemPyError
from spectrochempy.utils.meta import Meta
from spectrochempy_nmr import _check_nmrglue_installation
from spectrochempy_nmr.processing._fft_grid import descending_fft_grid
from spectrochempy_nmr.processing.fft_validation import _positive_scalar
from spectrochempy_nmr.processing.fft_validation import _require_fft_prevalidation
from spectrochempy_nmr.readers._channels import pad_channel_metadata
from spectrochempy_nmr.readers._channels import pair_traces
from spectrochempy_nmr.readers._channels import set_channel_data
from spectrochempy_nmr.readers._metadata import apply_reader_metadata_options

# ======================================================================================
# Constants
# ======================================================================================
FnMODE = ["undefined", "QF", "QSEQ", "TPPI", "STATES", "STATES-TPPI", "ECHO-ANTIECHO"]
AQ_mod = ["QF", "QSIM", "QSEQ", "DQD"]
_TOPSPIN_VENDOR_PARAMETER_UNITS = {
    "LB": ur.Hz,
    "PHC0": ur.deg,
    "PHC1": ur.deg,
}

nmr_valid_meta = [
    # ACQU
    # ('amp', ''),
    ("aq_mod", ""),
    ("aqseq", ""),  # ('aunm', ''),
    # ('autopos', ''),
    ("bf1", "MHz"),
    ("bf2", "MHz"),
    ("bf3", "MHz"),
    ("bf4", "MHz"),  # ('bf5', 'MHz'),
    # ('bf6', 'MHz'),
    # ('bf7', 'MHz'),
    # ('bf8', 'MHz'),
    # ('bytorda', ''),
    # ('cfdgtyp', ''),
    # ('cfrgtyp', ''),
    # ('chemstr', ''),
    ("cnst", ""),  # ('cpdprg', ''),
    # ('cpdprg1', ''),
    # ('cpdprg2', ''),
    # ('cpdprg3', ''),
    # ('cpdprg4', ''),
    # ('cpdprg5', ''),
    # ('cpdprg6', ''),
    # ('cpdprg7', ''),
    # ('cpdprg8', ''),
    # ('cpdprgb', ''),
    # ('cpdprgt', ''),
    ("d", "s"),
    ("date", ""),
    # ('dbl', ''),
    # ('dbp', ''),
    # ('dbp07', ''),
    # ('dbpnam0', ''),
    # ('dbpnam1', ''),
    # ('dbpnam2', ''),
    # ('dbpnam3', ''),
    # ('dbpnam4', ''),
    # ('dbpnam5', ''),
    # ('dbpnam6', ''),
    # ('dbpnam7', ''),
    # ('dbpoal', ''),
    # ('dbpoffs', ''),
    ("de", "us"),  # ('decbnuc', ''),
    # ('decim', ''),
    # ('decnuc', ''),
    # ('decstat', ''),
    ("digmod", ""),  # ('digtyp', ''),
    # ('dl', ''),
    # ('dp', ''),
    # ('dp07', ''),
    # ('dpname0', ''),
    # ('dpname1', ''),
    # ('dpname2', ''),
    # ('dpname3', ''),
    # ('dpname4', ''),
    # ('dpname5', ''),
    # ('dpname6', ''),
    # ('dpname7', ''),
    # ('dpoal', ''),
    # ('dpoffs', ''),
    # ('dqdmode', ''),
    # ('dr', ''),
    # ('ds', ''),
    # ('dslist', ''),
    # ('dspfirm', ''),
    # ('dspfvs', ''),
    # ('dtypa', ''),
    # ('exp', ''),
    # ('f1list', ''),
    # ('f2list', ''),
    # ('f3list', ''),
    # ('fcuchan', ''),
    # ('file_size', ''),
    # ('fl1', ''),
    # ('fl2', ''),
    # ('fl3', ''),
    # ('fl4', ''),
    ("fnmode", ""),  # ('fov', ''),
    # ('fq1list', ''),
    # ('fq2list', ''),
    # ('fq3list', ''),
    # ('fq4list', ''),
    # ('fq5list', ''),
    # ('fq6list', ''),
    # ('fq7list', ''),
    # ('fq8list', ''),
    # ('fs', ''),
    # ('ftlpgn', ''),
    # ('fw', ''),
    # ('gp031', ''),
    # ('gpnam0', ''),
    # ('gpnam1', ''),
    # ('gpnam10', ''),
    # ('gpnam11', ''),
    # ('gpnam12', ''),
    # ('gpnam13', ''),
    # ('gpnam14', ''),
    # ('gpnam15', ''),
    # ('gpnam16', ''),
    # ('gpnam17', ''),
    # ('gpnam18', ''),
    # ('gpnam19', ''),
    # ('gpnam2', ''),
    # ('gpnam20', ''),
    # ('gpnam21', ''),
    # ('gpnam22', ''),
    # ('gpnam23', ''),
    # ('gpnam24', ''),
    # ('gpnam25', ''),
    # ('gpnam26', ''),
    # ('gpnam27', ''),
    # ('gpnam28', ''),
    # ('gpnam29', ''),
    # ('gpnam3', ''),
    # ('gpnam30', ''),
    # ('gpnam31', ''),
    # ('gpnam4', ''),
    # ('gpnam5', ''),
    # ('gpnam6', ''),
    # ('gpnam7', ''),
    # ('gpnam8', ''),
    # ('gpnam9', ''),
    # ('gpx', ''),
    # ('gpy', ''),
    # ('gpz', ''),
    # ('grdprog', ''),
    # ('hdduty', ''),
    # ('hdrate', ''),
    # ('hgain', ''),
    # ('hl1', ''),
    # ('hl2', ''),
    # ('hl3', ''),
    # ('hl4', ''),
    # ('holder', ''),
    # ('hpmod', ''),
    # ('hpprgn', ''),
    # ('in', 's'),
    # ('inp', 's'),
    # ('instrum', ''),
    # ('l', ''),
    # ('lfilter', ''),
    # ('lgain', ''),
    # ('locked', ''),
    # ('lockfld', ''),
    # ('lockgn', ''),
    # ('lockpow', ''),
    # ('lockppm', ''),
    # ('locnuc', ''),
    # ('locphas', ''),
    # ('locshft', ''),
    # ('ltime', ''),
    ("masr", "Hz"),  # ('masrlst', ''),
    # ('nbl', ''),
    ("nc", ""),
    ("ns", ""),
    ("nuc1", ""),
    ("nuc2", ""),
    ("nuc3", ""),
    ("nuc4", ""),  # ('nuc5', ''),
    # ('nuc6', ''),
    # ('nuc7', ''),
    # ('nuc8', ''),
    ("nuclei", ""),
    ("nucleus", ""),
    ("o1", "Hz"),
    ("o2", "Hz"),
    ("o3", "Hz"),
    ("o4", "Hz"),  # ('o5', 'Hz'),
    # ('o6', 'Hz'),
    # ('o7', 'Hz'),
    # ('o8', 'Hz'),
    # ('obschan', ''),
    # ('overflw', ''),
    ("p", "us"),  # ('paps', ''),
    ("parmode", ""),  # ('pcpd', ''),
    ("ph_ref", ""),
    ("phcor", ""),  # ('php', ''),
    ("pl", ""),  # ('powmod', ''),
    # ('pr', ''),
    # ('prechan', ''),
    # ('prgain', ''),
    # ('probhd', ''),
    # ('prosol', ''),
    ("pulprog", ""),
    ("pw", "W"),  # ('qnp', ''),
    # ('qs', ''),
    # ('qsb', ''),
    # ('rd', ''),
    # ('recchan', ''),
    # ('recph', ''),
    ("rg", ""),  # ('ro', ''),
    # ('routwd1', ''),
    # ('routwd2', ''),
    # ('rpuused', ''),
    # ('rsel', ''),
    # ('s', ''),
    # ('seout', ''),
    ("sfo1", "MHz"),
    ("sfo2", "MHz"),
    ("sfo3", "MHz"),
    ("sfo4", "MHz"),  # ('sfo5', 'MHz'),
    # ('sfo6', 'MHz'),
    # ('sfo7', 'MHz'),
    # ('sfo8', 'MHz'),
    # ('solvent', ''),
    # ('sp', ''),
    # ('sp07', ''),
    # ('spectr', ''),
    # ('spnam0', ''),
    # ('spnam1', ''),
    # ('spnam10', ''),
    # ('spnam11', ''),
    # ('spnam12', ''),
    # ('spnam13', ''),
    # ('spnam14', ''),
    # ('spnam15', ''),
    # ('spnam16', ''),
    # ('spnam17', ''),
    # ('spnam18', ''),
    # ('spnam19', ''),
    # ('spnam2', ''),
    # ('spnam20', ''),
    # ('spnam21', ''),
    # ('spnam22', ''),
    # ('spnam23', ''),
    # ('spnam24', ''),
    # ('spnam25', ''),
    # ('spnam26', ''),
    # ('spnam27', ''),
    # ('spnam28', ''),
    # ('spnam29', ''),
    # ('spnam3', ''),
    # ('spnam30', ''),
    # ('spnam31', ''),
    # ('spnam4', ''),
    # ('spnam5', ''),
    # ('spnam6', ''),
    # ('spnam7', ''),
    # ('spnam8', ''),
    # ('spnam9', ''),
    # ('spoal', ''),
    # ('spoffs', ''),
    # ('subnam0', ''),
    # ('subnam1', ''),
    # ('subnam2', ''),
    # ('subnam3', ''),
    # ('subnam4', ''),
    # ('subnam5', ''),
    # ('subnam6', ''),
    # ('subnam7', ''),
    # ('subnam8', ''),
    # ('subnam9', ''),
    ("sw", "ppm"),
    ("sw_h", "Hz"),
    # ('swibox', ''),
    ("td", ""),  # ('td0', ''),
    ("te", "K"),  # ('te2', ''),
    # ('te3', ''),
    # ('teg', ''),
    # ('tl', ''),
    # ('tp', ''),
    # ('tp07', ''),
    # ('tpname0', ''),
    # ('tpname1', ''),
    # ('tpname2', ''),
    # ('tpname3', ''),
    # ('tpname4', ''),
    # ('tpname5', ''),
    # ('tpname6', ''),
    # ('tpname7', ''),
    # ('tpoal', ''),
    # ('tpoffs', ''),
    # ('tunhin', ''),
    # ('tunhout', ''),
    # ('tunxout', ''),
    # ('usera1', ''),
    # ('usera2', ''),
    # ('usera3', ''),
    # ('usera4', ''),
    # ('usera5', ''),
    # ('v9', ''),
    ("valist", ""),
    ("vclist", ""),
    ("vd", ""),
    ("vdlist", ""),
    ("vplist", ""),
    ("vtlist", ""),  # ('wbst', ''),
    # ('wbsw', ''),
    # ('ws', ''),
    # ('xgain', ''),
    # ('xl', ''),
    # ('yl', ''),
    # ('ymax_a', ''),
    # ('ymin_a', ''),
    # ('zgoptns', ''),
    # ('zl1', ''),
    # ('zl2', ''),
    # ('zl3', ''),
    # ('zl4', ''),
    # PROCS
    # ('absf1', ''),
    # ('absf2', ''),
    # ('absg', ''),
    # ('absl', ''),
    # ('acqt0', ''),
    # ('alpha', ''),
    # ('ampcoil', ''),
    # ('anavpt', ''),
    ("aqorder", ""),  # ('assfac', ''),
    # ('assfaci', ''),
    # ('assfacx', ''),
    # ('asswid', ''),
    # ('aunmp', ''),
    # ('axleft', ''),
    # ('axname', ''),
    # ('axnuc', ''),
    # ('axright', ''),
    # ('axtype', ''),
    # ('axunit', ''),
    # ('azfe', ''),
    # ('azfw', ''),
    # ('bc_mod', ''),
    # ('bcfw', ''),
    # ('bytordp', ''),
    # ('cagpars', ''),
    # ('coroffs', ''),
    # ('cy', ''),
    # ('datmod', ''),
    # ('dc', ''),
    # ('dfilt', ''),
    # ('dtypp', ''),
    # ('eretic', ''),
    # ('f1p', ''),
    # ('f2p', ''),
    # ('fcor', ''),
    # ('fntype', ''),
    # ('frqlo3', ''),
    # ('frqlo3n', ''),
    # ('ft_mod', ''),
    # ('ftsize', ''),
    # ('gamma', ''),
    # ('gb', 'Hz' ),
    # ('gpnam', ''),
    # ('grpdly', ''),
    ("inf", "us"),  # ('intbc', ''),
    # ('intscl', ''),
    # ('isen', ''),
    # ('lb', 'Hz' ),
    # ('lev0', ''),
    # ('linpstp', ''),
    # ('locsw', ''),
    # ('lpbin', ''),
    # ('maxi', ''),
    ("mc2", ""),  # ('mdd_csalg', ''),
    # ('mdd_cslambda', ''),
    # ('mdd_csniter', ''),
    # ('mdd_csnorm', ''),
    # ('mdd_cszf', ''),
    # ('mdd_mod', ''),
    # ('mddcexp', ''),
    # ('mddct_sp', ''),
    # ('mddf180', ''),
    # ('mddlambda', ''),
    # ('mddmemory', ''),
    # ('mddmerge', ''),
    # ('mddncomp', ''),
    # ('mddniter', ''),
    # ('mddnoise', ''),
    # ('mddphase', ''),
    # ('mddseed', ''),
    # ('mddsrsize', ''),
    # ('me_mod', ''),
    # ('mean', ''),
    # ('mi', ''),
    # ('mulexpno', ''),
    # ('nc_proc', ''),
    # ('ncoef', ''),
    # ('nlev', ''),
    # ('nlogch', ''),
    # ('noisf1', ''),
    # ('noisf2', ''),
    # ('novflw', ''),
    # ('nsp', ''),
    # ('nth_pi', ''),
    # ('nusamount', ''),
    # ('nusfpnz', ''),
    # ('nusjsp', ''),
    # ('nuslist', ''),
    # ('nusseed', ''),
    # ('nust2', ''),
    # ('nustd', ''),
    # ('nzp', ''),
    ("offset", ""),
    # ('pacoil', ''),
    # ('pc', ''),
    # ('pexsel', ''),
    # ('ph_mod', ''),
    ("phc0", "deg"),
    ("phc1", "deg"),  # ('phlist', ''),
    # ('pknl', ''),
    # ('plstep', ''),
    # ('plstrt', ''),
    # ('plw', ''),
    # ('plwmax', ''),
    # ('pparmod', ''),
    # ('ppdiag', ''),
    # ('ppiptyp', ''),
    # ('ppmpnum', ''),
    # ('ppresol', ''),
    # ('pqphase', ''),
    # ('pqscale', ''),
    # ('pscal', ''),
    # ('psign', ''),
    # ('pynm', ''),
    # ('pynmp', ''),
    # ('recpre', ''),
    # ('recprfx', ''),
    # ('recsel', ''),
    ("reverse", ""),  # ('s_dev', ''),
    # ('selrec', ''),
    ("sf", "MHz"),  # ('si', ''),
    # ('sigf1', ''),
    # ('sigf2', ''),
    # ('sino', ''),
    # ('siold', ''),
    # ('solvold', ''),
    # ('spectyp', ''),
    # ('spincnt', ''),
    # ('spnam', ''),
    # ('sppex', ''),
    # ('spw', ''),
    # ('sreglst', ''),
    # ('ssb', ''),
    # ('stsi', ''),
    # ('stsr', ''),
    # ('subnam', ''),
    ("sw_p", ""),  # ('swfinal', ''),
    # ('symm', ''),
    # ('tdeff', ''),
    # ('tdoff', ''),
    # ('te1', ''),
    # ('te4', ''),
    # ('te_pidx', ''),
    # ('te_stab', ''),
    # ('ti', ''),
    # ('tilt', ''),
    # ('tm1', ''),
    # ('tm2', ''),
    # ('toplev', ''),
    # ('userp1', ''),
    # ('userp2', ''),
    # ('userp3', ''),
    # ('userp4', ''),
    # ('userp5', ''),
    # ('wdw', ''),
    # ('xdim', ''),
    # ('ymax_p', ''),
    # ('ymin_p', ''),
    # ('zgoptns', ''),
    # ('zl1', ''),
    # ('zl2', ''),
    # ('zl3', ''),
    # ('zl4', ''),
]

# ======================================================================================
# Digital filter functions
# ======================================================================================
# Extracted from nmrglue.fileio.bruker.py (BSD License)

# Table of points to frequency shift Bruker data to remove digital filter
# (Phase is 360 degrees * num_pts)
# This table is an 'un-rounded' version base on the table by
# W.M. Westler and F. Abildgaard's offline processing note, online at:
# http://www.boc.chem.uu.nl/static/local/prospectnd/dmx_digital_filters.html
# and the updated table with additional entries at:
# http://sbtools.uchc.edu/help/nmr/nmr_toolkit/bruker_dsp_table.asp

# The rounding in the above tables appear to be based on k / (2*DECIM)
# for example 2: 44.75   = 44 + 3/4
#             4: 66.625  = 66 + 5/8
#             8: 68.563 ~= 68 + 9/16 = 68.5625
# Using this the un-rounded table was created by checking possible unrounded
# fracions which would round to those in the original table.

bruker_dsp_table = {
    10: {
        2: 44.75,
        3: 33.5,
        4: 66.625,
        6: 59.083333333333333,
        8: 68.5625,
        12: 60.375,
        16: 69.53125,
        24: 61.020833333333333,
        32: 70.015625,
        48: 61.34375,
        64: 70.2578125,
        96: 61.505208333333333,
        128: 70.37890625,
        192: 61.5859375,
        256: 70.439453125,
        384: 61.626302083333333,
        512: 70.4697265625,
        768: 61.646484375,
        1024: 70.48486328125,
        1536: 61.656575520833333,
        2048: 70.492431640625,
    },
    11: {
        2: 46.0,
        3: 36.5,
        4: 48.0,
        6: 50.166666666666667,
        8: 53.25,
        12: 69.5,
        16: 72.25,
        24: 70.166666666666667,
        32: 72.75,
        48: 70.5,
        64: 73.0,
        96: 70.666666666666667,
        128: 72.5,
        192: 71.333333333333333,
        256: 72.25,
        384: 71.666666666666667,
        512: 72.125,
        768: 71.833333333333333,
        1024: 72.0625,
        1536: 71.916666666666667,
        2048: 72.03125,
    },
    12: {
        2: 46.0,
        3: 36.5,
        4: 48.0,
        6: 50.166666666666667,
        8: 53.25,
        12: 69.5,
        16: 71.625,
        24: 70.166666666666667,
        32: 72.125,
        48: 70.5,
        64: 72.375,
        96: 70.666666666666667,
        128: 72.5,
        192: 71.333333333333333,
        256: 72.25,
        384: 71.666666666666667,
        512: 72.125,
        768: 71.833333333333333,
        1024: 72.0625,
        1536: 71.916666666666667,
        2048: 72.03125,
    },
    13: {
        2: 2.75,
        3: 2.8333333333333333,
        4: 2.875,
        6: 2.9166666666666667,
        8: 2.9375,
        12: 2.9583333333333333,
        16: 2.96875,
        24: 2.9791666666666667,
        32: 2.984375,
        48: 2.9895833333333333,
        64: 2.9921875,
        96: 2.9947916666666667,
    },
}


def _remove_digital_filter(dic, data):
    """
    Remove the digital filter from Bruker data.

    Algorithm follows nmrglue ``rm_dig_filter`` (BSD license, see
    NMRGLUE_LICENSE.rst), with one improvement: ``DSPFVS < 10`` is clamped
    to 10 (default for DQD) instead of raising, so older Bruker files
    remain readable.

    Parameters
    ----------
    dic : dict
        Bruker parameter dictionary. Must contain ``acqus`` with
        ``DECIM`` and ``DSPFVS``; ``GRPDLY`` is optional.
    data : ndarray
        NMR data (complex). The last axis is the direct dimension.

    Returns
    -------
    ndarray
        Data with the digital filter removed (delay corrected and tail
        truncated). The input dictionary is not modified.

    Raises
    ------
    ValueError
        If ``acqus`` parameters are missing or the DECIM/DSPFVS
        combination is not in the lookup table.
    """
    if "acqus" not in dic:
        raise ValueError("dictionary does not contain acqus parameters")

    if "DECIM" not in dic["acqus"]:
        raise ValueError("dictionary does not contain DECIM parameter")
    decim = dic["acqus"]["DECIM"]

    if "DSPFVS" not in dic["acqus"]:
        raise ValueError("dictionary does not contain DSPFVS parameter")
    dspfvs = dic["acqus"]["DSPFVS"]

    grpdly = dic["acqus"].get("GRPDLY", 0)

    if grpdly > 0:
        phase = float(grpdly)
    elif dspfvs >= 14:
        phase = 0.0
    else:
        if dspfvs < 10:
            # Clamp to DSPFVS=10 (DQD default). No Bruker specification
            # confirms this phase is correct for DSPFVS=0..9; it is the
            # best available guess. Values < 0 are also clamped here.
            dspfvs = 10
        if dspfvs not in bruker_dsp_table:
            raise ValueError("dspfvs not in lookup table")
        if decim not in bruker_dsp_table[dspfvs]:
            raise ValueError("decim not in lookup table")
        phase = bruker_dsp_table[dspfvs][decim]

    return _correct_digital_filter_time(data, phase)


def _correct_digital_filter_time(data, phase):
    from ..processing.digital_filter import correct_delay_time

    return correct_delay_time(data, phase)


# ======================================================================================
# Bruker topspin import function
# ======================================================================================


def read_topspin(*paths, **kwargs):
    r"""
    Open TopSpin Bruker NMR spectra.

    Parameters
    ----------
    *paths : str or path-like, optional
        TopSpin experiment directories, raw ``fid`` or ``ser`` files, or
        processed data such as ``pdata/1/1r``. Pass several paths or a list
        to read multiple experiments.
    expno : int or str, optional
        Experiment number to select inside a dataset directory.
    procno : int or str, optional
        Processing number to select when resolving a dataset directory.
        When reading a raw file directly, pass a string to select the
        associated processing metadata directory (default ``"1"``).
    processed : bool, optional, default: False
        Select processed data when reading an experiment directory directly
        or when searching multiple experiments with ``iterdir=True``.
    iterdir : bool, optional, default: False
        Search the directory tree for TopSpin files.
    glob : str, optional
        Glob pattern for selecting data files within a directory.
    proc_axis : `bool`, optional, default: `False`
        Select the processing parameters (``OFFSET``, ``SW_p``, ``SF`` in
        ``procs``/``proc2s``) as the source for processed spectral axes,
        following the TopSpin convention: the first point is at ``OFFSET``,
        the bin width is ``SW_p / (SF * SI)``, and the last sample is at
        ``OFFSET - (SI - 1) * SW_p / (SF * SI)``.  Only full spectra are
        supported (``STSR``/``STSI`` extraction triggers a warning and
        falls back to the acquisition-based axis).

        The default (``False``) derives axes from acquisition parameters
        (``SFO1``, ``SW``) with the carrier at index ``SI // 2``. The
        two references can disagree when a spectrum was re-referenced
        during processing.  This option selects the axis parameter source;
        it does not replay or apply vendor processing.  Has no effect on
        raw FID/SER time-domain axes.
    remove_digital_filter : `bool`, optional, default: `False`
        Remove the Bruker digital filter (group delay correction) from raw
        FID/SER data at import. Set to `True` to request the legacy correction.
    remove_dc_offset : `bool`, optional, default: `False`
        Remove the receiver DC offset from the FID before digital filter
        removal. This subtracts the mean of each row along the last axis,
        which removes the spike at the centre of the spectrum caused by the
        receiver DC offset.
    quadrature : {"qf", "states", "states-tppi", "echo-antiecho"}, optional
        Supply the F1 acquisition mode for a SER with missing or undefined
        acquisition and processing mode parameters.
    phase_cycle : {"paired"}, optional
        Read uniform excitation phases and adjacent 0/180 SPAM scans without
        selecting a coherence. Use ``Experiment.select_coherence()`` next.
        F1 dwell defaults to IN[0]. Qualified layouts contain 7 or 11 phases.
    allow_partial : bool, optional
        With ``phase_cycle="paired"``, explicitly discard one incomplete cycle
        after the declared increments. Counts are recorded in acquisition metadata.
    indirect_dwell : float or {"IN[0]"}, optional
        Calibrate the F1 time step of a uniform States SER, in seconds.
        ``"IN[0]"`` explicitly selects the first acquisition increment.
        This reads uncorrected States pairs without scan/gain scaling.
    use_tdeff : bool, optional, default: False
        Select the complete States traces declared by ``proc2s TDeff``.
        With this option, F1 calibration uses ``indirect_dwell`` when given,
        otherwise the indirect acquisition spectral width.
    use_list : bool or str, optional, default: False
        Use a list of values in seconds for the indirect coordinate of
        pseudo-2D data. Set to ``True`` for ``vdlist`` or give the list filename
        relative to the experiment directory.
    **kwargs : keyword parameters, optional
        See Other Parameters.

    Returns
    -------
    NDDataset or ScpObjectList of NDDataset
        One dataset, or a list of datasets if several are returned.

    Other Parameters
    ----------------
    description : str, optional
        Override the dataset description.
    directory : path-like, optional
        Base directory for resolving relative paths.
    merge : bool, optional, default: False
        Stack compatible datasets when reading multiple inputs.
    origin : str, optional
        Override the dataset origin label (default ``"topspin"``).
    sortbydate : bool, optional, default: True
        Sort merged datasets by acquisition date when available.

    See Also
    --------
    read : Select an NMR reader by file type or protocol.

    Examples
    --------
    Reading a single TopSpin file

    >>> scp.nmr.read('irdata/topspin/1/pdata/1/1r')
    NDDataset: [float64] a.u. (shape: (y:1, x:16384))

    Selecting processing-parameter axes for a processed spectrum

    .. code-block:: python

        nd = scp.nmr.read("irdata/topspin/1/pdata/1/1r", proc_axis=True)
        nd.x[0]

    The first coordinate is 253.0909 ppm.

    """
    if not isinstance(kwargs.get("use_tdeff", False), bool):
        raise TypeError("use_tdeff must be a boolean")
    phase_cycle = kwargs.get("phase_cycle")
    if phase_cycle is not None:
        if phase_cycle != "paired":
            raise ValueError("phase_cycle must be 'paired'")
        if any(
            kwargs.get(key)
            for key in (
                "processed",
                "use_tdeff",
                "use_list",
                "quadrature",
                "remove_dc_offset",
                "remove_digital_filter",
            )
        ):
            raise ValueError(
                "Read paired phase cycles uncorrected without quadrature or pair selection"
            )
    if not isinstance(kwargs.get("allow_partial", False), bool):
        raise TypeError("allow_partial must be a boolean")
    if kwargs.get("allow_partial") and phase_cycle is None:
        raise ValueError("allow_partial requires phase_cycle='paired'")
    dwell = kwargs.get("indirect_dwell")
    if dwell is not None and not (
        isinstance(dwell, str)
        and dwell == "IN[0]"
        or isinstance(dwell, Real)
        and not isinstance(dwell, (bool, np.bool_))
        and np.isfinite(dwell)
        and dwell > 0
    ):
        raise ValueError("indirect_dwell must be positive seconds or 'IN[0]'")
    quadrature = kwargs.get("quadrature")
    if quadrature is not None and quadrature not in (
        "qf",
        "states",
        "states-tppi",
        "echo-antiecho",
    ):
        raise ValueError("quadrature must be qf, states, states-tppi or echo-antiecho")
    if (dwell is not None or kwargs.get("use_tdeff", False)) and kwargs.get(
        "processed", False
    ):
        raise ValueError("States pair selection requires a raw SER")
    kwargs["filetypes"] = ["TopSpin files (1r, 1i, *dir/*, 1r/*)"]
    kwargs["protocol"] = ["topspin"]
    importer = Importer()
    return importer(*paths, **kwargs)


def _get_files(path, typ="acqu"):
    files = []
    for i in ["", 2, 3]:
        f = path / f"{typ}{i}"
        if f.exists():
            files.append(f)
        f = path / f"{typ}{i}s"
        if f.exists():
            files.append(f)
    return files


def _convert_topspin_vendor_parameter_value(key, value):
    unit = _TOPSPIN_VENDOR_PARAMETER_UNITS.get(key)
    if unit is None:
        return value

    if isinstance(value, bool):
        return value

    if isinstance(value, list | tuple):
        if all(
            isinstance(item, int | float) and not isinstance(item, bool)
            for item in value
        ):
            return np.array(value) * unit
        return value

    if isinstance(value, np.ndarray):
        if np.issubdtype(value.dtype, np.number) and not np.issubdtype(
            value.dtype, np.bool_
        ):
            return value * unit
        return value

    if isinstance(value, int | float):
        return value * unit

    return value


def _build_topspin_nmr_processing(dic):
    nmr_processing = {
        "observed_state": {
            "processing_history": "not_established",
        },
    }

    procs = dic.get("procs")
    if not procs:
        return nmr_processing

    parameters = {}
    for key, value in procs.items():
        if key.startswith("_"):
            continue
        parameters[key] = _convert_topspin_vendor_parameter_value(key, value)

    nmr_processing["vendor_profile"] = {
        "vendor": "bruker",
        # Use a JSON-stable sequence here so save/load preserves the exact shape.
        "source_files": ["procs"],
        "parameters": parameters,
    }

    return nmr_processing


def _proc_file_key(axis, parmode):
    if axis == parmode:
        return "procs"
    return f"proc{parmode + 1 - axis}s"


def _validate_proc_axis(dic, data, parmode):
    use_proc = [False] * (parmode + 1)
    for axis in range(parmode + 1):
        key = _proc_file_key(axis, parmode)
        proc = dic.get(key) or {}
        file_si = proc.get("SI")
        stsr = proc.get("STSR", 0) or 0
        stsi = proc.get("STSI", 0) or 0
        extracted = stsr != 0 or (stsi != 0 and stsi != file_si)
        if extracted:
            warning_(
                f"proc_axis=True does not support extracted spectra "
                f"(STSR={stsr}, STSI={stsi} in '{key}', SI={file_si}).  "
                f"The processing parameters describe the full spectral "
                f"grid; building an axis from them would stretch the "
                f"extracted region.  Using the acquisition-based axis for "
                f"this dimension.",
                stacklevel=2,
            )
            continue
        if file_si is not None and int(file_si) != data.shape[axis]:
            warning_(
                f"proc_axis=True: SI in '{key}' ({int(file_si)}) differs "
                f"from the stored data size ({data.shape[axis]}) on "
                f"dimension {axis}.  The spectral axis may be incorrect.",
                stacklevel=2,
            )
        offset = proc.get("OFFSET")
        sw_p = proc.get("SW_p")
        sf = proc.get("SF")
        missing = [
            name
            for name, val in [("OFFSET", offset), ("SW_p", sw_p), ("SF", sf)]
            if val is None
        ]
        if missing:
            warning_(
                f"proc_axis=True requires OFFSET, SW_p and SF in '{key}'. "
                f"Missing on dimension {axis}: {', '.join(missing)}.  "
                f"Using the acquisition-based axis for this dimension.",
                stacklevel=2,
            )
            continue
        if not (sw_p > 0) or not (sf > 0):
            warning_(
                f"proc_axis=True: SW_p={sw_p} or SF={sf} in '{key}' is "
                f"not positive on dimension {axis}.  Using the "
                f"acquisition-based axis for this dimension.",
                stacklevel=2,
            )
            continue
        use_proc[axis] = True
    return use_proc


def _read_pdata_fallback(directory, acqus_files, procs_files):
    from nmrglue import bruker  # noqa: PLC0415

    return bruker.read_pdata(
        directory,
        acqus_files=acqus_files,
        procs_files=list(procs_files),
        all_components=True,
    )


def _read_processed_data(directory, acqus_files, procs_files, *, proc_axis, use_list):
    from inspect import signature  # noqa: PLC0415

    from nmrglue import interop  # noqa: PLC0415

    from spectrochempy_nmr.interop import from_interop  # noqa: PLC0415

    one_dimensional = (directory / "1r").is_file()
    converted = None
    if one_dimensional:
        try:
            stored = interop.read_bruker_pdata(
                directory,
                acqus_files=acqus_files,
                procs_files=procs_files,
                all_components=True,
            )
            normalized = interop.normalize_bruker_pdata(
                stored,
                axis_reference="processing" if proc_axis else "acquisition",
                normalize_receiver_gain=True,
            )
            acquisition_frequency = normalized.acquisition.get(
                "acquisition_frequency_mhz"
            )
            if acquisition_frequency is None:
                raise ValueError("TopSpin pdata requires an acquisition frequency")
            candidate = from_interop(normalized)
            coord = candidate.x.to("ppm")
            coord.meta["acquisition_frequency"] = acquisition_frequency * ur.MHz
            coord.meta["reference_frequency"] = (
                normalized.axes[0].reference.observation_frequency * ur.MHz
            )
            candidate.set_coordset(x=coord)
            # Retain legacy display metadata from the same parse. Signal
            # values, corrections and the calibrated grid come from interop.
            return stored.metadata, candidate.data, candidate
        except ValueError:
            # The public reader also accepts spectra outside the calibrated profile.
            pass
    elif all((directory / name).is_file() for name in ("2rr", "2ri", "2ir", "2ii")):
        if (
            not use_list
            and "axis_reference"
            in signature(interop.normalize_bruker_pdata_2d).parameters
        ):
            try:
                stored = interop.read_bruker_pdata_2d(
                    directory, acqus_files=acqus_files, procs_files=procs_files
                )
                normalized = interop.normalize_bruker_pdata_2d(
                    stored, axis_reference="processing" if proc_axis else "acquisition"
                )
                candidate = from_interop(normalized)
            except (ValueError, NotImplementedError):
                pass
            else:
                return stored.metadata, candidate.data[0].real, candidate
        try:
            stored = interop.read_bruker_pdata_2d(directory)
        except ValueError:
            pass
        else:
            converted = from_interop(interop.normalize_bruker_pdata_2d(stored))

    if converted is not None:
        # Keep the public reader's parameter selection, axes and gain.
        from nmrglue import bruker  # noqa: PLC0415

        metadata = bruker.read_procs_file(directory, list(procs_files))
        metadata.update(bruker.read_acqus_file(directory, acqus_files))
        return metadata, list(converted.data), None

    metadata, data = _read_pdata_fallback(directory, acqus_files, procs_files)
    return metadata, data, None


def _read_normalized_fid(
    directory, acqus_files, procs_files, *, remove_filter, remove_dc
):
    from inspect import signature  # noqa: PLC0415

    from nmrglue import interop  # noqa: PLC0415

    from spectrochempy_nmr.interop import from_interop  # noqa: PLC0415

    normalize = interop.normalize_bruker_fid
    if "preserve_storage" not in signature(normalize).parameters:
        return None
    try:
        stored = interop.read_bruker_fid(
            directory,
            acqus_files=acqus_files,
            procs_files=procs_files,
            read_pulseprogram=(directory / "pulseprogram").is_file(),
        )
        normalized = normalize(
            stored,
            preserve_storage=True,
            remove_dc_offset=remove_dc,
            remove_digital_filter="if-decimated" if remove_filter else False,
            normalize_scan_gain=True,
        )
        if normalized.acquisition.get("observation_frequency_mhz") is None:
            return None
        dataset = from_interop(normalized)
    except ValueError:
        return None
    coord = dataset.x.to("us")
    coord.title = "F1 acquisition time"
    coord.meta["acquisition_frequency"] = (
        normalized.acquisition["observation_frequency_mhz"] * ur.MHz
    )
    dataset.set_coordset(x=coord)
    dataset.meta.acquisition_encoding = tuple(normalized.encoding)
    return stored.metadata, dataset


def _interrupted_states_tppi_counts(directory, meta, data):
    direct = meta.get("acqus", {})
    indirect = meta.get("acqu2s", {})
    acquired = indirect.get("TD")
    if (
        data.ndim != 2
        or direct.get("PARMODE") != 1
        or direct.get("AQ_mod") != 3
        or direct.get("FnTYPE", 0) != 0
        or indirect.get("FnMODE") != 5
        or not _is_bruker_mode_integer(acquired)
        or not 4 <= acquired < data.shape[0]
        or data.shape[0] % 2
        or any((directory / name).exists() for name in ("nuslist", "acqu3s", "acqu4s"))
        or np.any(data[acquired:])
    ):
        return None
    return {
        "stored_traces": data.shape[0],
        "acquired_traces": acquired,
        "paired_traces": acquired - acquired % 2,
    }


def _select_interrupted_states_tppi(directory, stored):
    """Select an explicit acquired prefix for the provider's paired normalizer."""
    from dataclasses import replace  # noqa: PLC0415

    counts = _interrupted_states_tppi_counts(directory, stored.metadata, stored.data)
    if counts is None:
        raise ValueError("Expected an interrupted States-TPPI SER with zero padding")
    paired = counts["paired_traces"]
    data = stored.data[:paired]
    meta = stored.metadata
    return replace(
        stored,
        data=data,
        components=(replace(stored.components[0], data=data),),
        metadata={**meta, "acqu2s": {**meta["acqu2s"], "TD": paired}},
        dimensions={**stored.dimensions, "shape": data.shape},
    ), counts


def _aligned_complex_ser_traces(meta, data, *, default_data_type=None):
    direct = meta.get("acqus", {})
    td = direct.get("TD")
    data_type = direct.get("DTYPA", default_data_type)
    if (
        not np.iscomplexobj(data)
        or data.ndim not in (1, 2)
        or not _is_bruker_mode_integer(td)
        or td < 4
        or td % 2
        or data_type not in (0, 2)
    ):
        return None
    word_bytes = 8 if data_type == 2 else 4
    trace_bytes = ((td * word_bytes + 1023) // 1024) * 1024
    samples_per_trace = trace_bytes // (2 * word_bytes)
    if data.size % samples_per_trace or meta.get("FILE_SIZE") != (
        data.size * 2 * word_bytes
    ):
        return None
    return data.reshape(-1, samples_per_trace)


def _recover_interrupted_states_tppi(directory, meta, data):
    traces = _aligned_complex_ser_traces(meta, data)
    if traces is None:
        return data, None
    counts = _interrupted_states_tppi_counts(directory, meta, traces)
    if counts is None:
        return data, None
    return traces[: counts["paired_traces"], : meta["acqus"]["TD"] // 2], counts


def _read_normalized_ser(
    directory, acqus_files, procs_files, *, remove_filter, remove_dc
):
    from inspect import signature  # noqa: PLC0415

    from nmrglue import interop  # noqa: PLC0415

    from spectrochempy_nmr.interop import from_interop  # noqa: PLC0415

    if not any(path.name in ("proc", "procs") for path in procs_files) or not any(
        path.name in ("proc2", "proc2s") for path in procs_files
    ):
        return None
    try:
        _require_fft_prevalidation()
    except NotImplementedError:
        return None
    profiles = (
        (None, interop.read_bruker_ser, "normalize_bruker_ser_qf", "qf_only"),
        (
            "states",
            interop.read_bruker_ser_storage,
            "normalize_bruker_ser_states",
            "states_only",
        ),
        (
            "states-tppi",
            interop.read_bruker_ser_storage,
            "normalize_bruker_ser_states_tppi",
            "states_tppi_only",
        ),
        (
            "echo-antiecho",
            interop.read_bruker_ser_storage,
            "normalize_bruker_ser_echo_antiecho",
            "echo_antiecho_only",
        ),
    )
    for profile, read, normalizer, preflight in profiles:
        normalize = getattr(interop, normalizer, None)
        if normalize is None or preflight not in signature(read).parameters:
            continue
        options = {preflight: True}
        normalizer_options = {}
        options["read_pulseprogram"] = (directory / "pulseprogram").is_file()
        if profile is not None:
            normalizer_options["preserve_storage"] = True
        try:
            interrupted = None
            try:
                stored = read(
                    directory,
                    acqus_files=acqus_files,
                    procs_files=procs_files,
                    **options,
                )
                selected = stored
            except ValueError as exc:
                # The provider checks mode and dimensionality before paired TD.
                if (
                    profile != "states-tppi"
                    or str(exc) != "Bruker SER requires complete paired TD geometry"
                ):
                    raise
                stored = read(
                    directory,
                    acqus_files=acqus_files,
                    procs_files=procs_files,
                    read_pulseprogram=options["read_pulseprogram"],
                )
                selected, interrupted = _select_interrupted_states_tppi(
                    directory, stored
                )
            normalized = normalize(
                selected,
                remove_dc_offset=remove_dc,
                remove_digital_filter=remove_filter,
                normalize_scan_gain=True,
                fft_presentation=True,
                **normalizer_options,
            )
            if any(
                "display_axis" not in axis
                for axis in normalized.acquisition["fft_presentation"].values()
            ):
                return None
            dataset = from_interop(
                normalized,
                profile=profile if profile in ("states", "states-tppi") else None,
            )
        except (OSError, ValueError):
            continue
        indirect = stored.metadata.get("acqu2s", stored.metadata.get("acqu2", {}))
        if not _is_bruker_mode_integer(indirect.get("FnMODE")):
            return None
        dataset.meta.acquisition_encoding = (
            tuple(stored.encoding) if profile is None else (profile.upper(), "DQD")
        )
        if interrupted is not None:
            dataset.meta.interrupted_states_tppi = interrupted
            dataset.meta.source_metadata["acqu2s"]["TD"] = interrupted[
                "acquired_traces"
            ]
        return selected.metadata, dataset
    return None


def _is_bruker_mode_integer(mode):
    return isinstance(mode, (int, np.integer)) and not isinstance(mode, bool)


def _acquisition_width(meta, axis, stored_width):
    width = meta.sw[axis] if meta.sw is not None else None
    frequency = meta.sfo1[axis] if meta.sfo1 is not None else None
    if _positive_scalar(width) and _positive_scalar(frequency):
        calculated = (width.m * frequency * 1e-6).to("Hz")
        if _positive_scalar(calculated):
            return calculated
    return stored_width


def _require_guarded_ser_core():
    try:
        _require_fft_prevalidation()
    except NotImplementedError:
        raise SpectroChemPyError(
            "Reading a Bruker SER with unsupported or undetermined F1 quadrature or missing "
            "F1 spectral width, or with nonuniform sampling, requires "
            "SpectroChemPy 1.2.0 or later."
        ) from None


def _read_raw_data(directory, filename, acqus_files, procs_files):
    from nmrglue import bruker  # noqa: PLC0415

    return bruker.read(
        directory,
        bin_file=filename if filename in ("fid", "ser") else None,
        acqus_files=acqus_files,
        procs_files=list(procs_files),
        read_pulseprogram=(directory / "pulseprogram").is_file(),
        recover_shape=False,
        read_nus_schedule=False,
        legacy_layout=True,
    )


def _bruker_nus_schedule(directory, indirect, trace_count, *, paired):
    from nmrglue import bruker  # noqa: PLC0415

    planned = indirect.get("NusTD")
    full_points = (
        planned // 2
        if paired
        and _is_bruker_mode_integer(planned)
        and planned % 2 == 0
        and trace_count <= planned <= np.iinfo(np.intp).max
        else None
    )
    indices = None
    try:
        schedule = bruker.read_nuslist(directory) if full_points is not None else []
    except (OSError, ValueError):
        schedule = []
    if (
        schedule
        and len(schedule) * 2 == trace_count
        and len(set(schedule)) == len(schedule)
        and all(len(row) == 1 and 0 <= row[0] < full_points for row in schedule)
    ):
        indices = [row[0] for row in schedule]
    return {"indices": indices, "full_points": full_points}


def _require_specialized_ser(path):
    if not path.exists():
        if path.parent.is_dir() and any(path.parent.iterdir()):
            raise SpectroChemPyError(
                f"Missing raw SER: {path}. Keep the complete experiment folder, "
                "including its signal and parameter files."
            )
        raise FileNotFoundError(path)


@_importer_method
def _read_topspin(*args, **kwargs):
    _check_nmrglue_installation()
    dataset, path = args
    if kwargs.get("phase_cycle") == "paired":
        if path.name != "ser":
            raise SpectroChemPyError("Paired phase-cycle reading requires a raw SER")
        _require_specialized_ser(path)
        from .multiplex_spam import read_paired_fids

        try:
            dataset = read_paired_fids(
                path,
                procno=kwargs.get("procno", "1"),
                allow_partial=kwargs.get("allow_partial", False),
                indirect_dwell=kwargs.get("indirect_dwell"),
            )
        except FileNotFoundError as exc:
            raise SpectroChemPyError(
                f"{exc}. Keep the complete experiment folder, including its "
                "parameter files. For an incomplete downloaded example, see "
                "https://www.spectrochempy.fr/projects/nmr/latest/"
                "getting_started/example_data.html"
            ) from exc
        except ValueError as exc:
            raise SpectroChemPyError(str(exc)) from exc
        apply_reader_metadata_options(dataset, kwargs, default_origin="topspin")
        dataset.meta.readonly = True
        return dataset
    if kwargs.get("indirect_dwell") is not None or kwargs.get("use_tdeff", False):
        if path.name != "ser":
            raise SpectroChemPyError("States pair selection requires a raw SER")
        if kwargs.get("use_list") or kwargs.get("quadrature") not in (None, "states"):
            raise SpectroChemPyError(
                "States pair selection requires uniform States quadrature"
            )
        if kwargs.get("remove_digital_filter") or kwargs.get("remove_dc_offset"):
            raise SpectroChemPyError(
                "Read States pairs uncorrected, then process with Experiment"
            )
        _require_specialized_ser(path)
        from .states_fids import read_states_fids

        try:
            dataset = read_states_fids(
                path,
                procno=kwargs.get("procno", "1"),
                use_tdeff=kwargs.get("use_tdeff", False),
                indirect_dwell=kwargs.get("indirect_dwell"),
                quadrature=kwargs.get("quadrature"),
            )
        except FileNotFoundError as exc:
            raise SpectroChemPyError(
                f"{exc}. Keep the complete experiment folder, including its "
                "parameter files. For an incomplete downloaded example, see "
                "https://www.spectrochempy.fr/projects/nmr/latest/"
                "getting_started/example_data.html"
            ) from exc
        except ValueError as exc:
            raise SpectroChemPyError(str(exc)) from exc
        apply_reader_metadata_options(dataset, kwargs, default_origin="topspin")
        dataset.meta.readonly = True
        return dataset

    # is-it a processed dataset file (1r, 2rr ....) ?
    processed = bool(path.match("pdata/*/*"))
    # ----------------------------------------------------------------------------------
    # start reading ....
    # ----------------------------------------------------------------------------------
    parents = path.parents

    # Get data and acquisition parameters

    if not processed:
        # a fid or a ser has been selected
        f_expno = parents[0]
        expno = f_expno.name
        procno = kwargs.get("procno", "1")
        f_procno = f_expno / "pdata" / procno
        f_name = parents[1]

    else:
        # a processes spectra has been selected (1r, ....)
        f_procno = parents[0]
        procno = f_procno.name
        f_expno = parents[2]
        expno = f_expno.name
        f_name = parents[3]

    acqus_files = _get_files(f_expno, "acqu")
    procs_files = _get_files(f_procno, "proc")

    processed_components = None
    normalized_dataset = None
    interrupted = None
    aligned_nus = False
    if not processed:
        remove_filter = bool(kwargs.get("remove_digital_filter", False))
        remove_dc = bool(kwargs.get("remove_dc_offset", False))
        normalized = None
        if path.name == "fid":
            normalized = _read_normalized_fid(
                f_expno,
                acqus_files,
                procs_files,
                remove_filter=remove_filter,
                remove_dc=remove_dc,
            )
        elif path.name == "ser" and not kwargs.get("use_list", False):
            normalized = _read_normalized_ser(
                f_expno,
                acqus_files,
                procs_files,
                remove_filter=remove_filter,
                remove_dc=remove_dc,
            )
        if normalized is None:
            dic, data = _read_raw_data(f_expno, path.name, acqus_files, procs_files)
            direct = dic.get("acqus", {})
            aligned_nus = (
                path.name == "ser"
                and direct.get("FnTYPE") == 2
                and direct.get("PARMODE") == 1
                and direct.get("AQ_mod") in (1, 3)
            )
            if aligned_nus:
                data = _aligned_complex_ser_traces(dic, data, default_data_type=0)
                if data is None or not len(data):
                    raise SpectroChemPyError(
                        "Bruker NUS SER has an incomplete storage trace"
                    )
            elif path.name == "ser" and not kwargs.get("use_list", False):
                data, interrupted = _recover_interrupted_states_tppi(f_expno, dic, data)
        else:
            dic, normalized_dataset = normalized
            data = normalized_dataset.data
            if normalized_dataset.meta.component_axis == "c":
                data = data[0]

        # Look the case when the reshaping was not correct
        # for example, this happens when the number
        # of accumulated row was incomplete
        if path.name in ["ser"] and data.ndim == 1:
            # we must reshape using the acqu parameters
            _acqu2 = dic.get("acqu2s", dic.get("acqu2", {}))
            _acqu = dic.get("acqus", dic.get("acqu", {}))
            td1 = _acqu2.get("TD")
            if td1 is not None:
                try:
                    data = data.reshape(td1, -1)
                except ValueError:
                    td = _acqu.get("TD")
                    if td is not None:
                        data = data.reshape(-1, td // 2)
                    else:
                        raise KeyError(
                            "Inconsistency between TD's and data size"
                        ) from None

            # reduce to td
            ntd = _acqu.get("TD", dic.get("acqus", {}).get("TD", 0)) // 2
            data = data[..., :ntd]

        if normalized_dataset is None:
            if path.name == "ser":
                data = data * np.exp(-1j * np.pi / 2.0)
            if remove_dc:
                data = data - data.mean(axis=-1, keepdims=True)

            if remove_filter and dic["acqus"]["DECIM"] > 1:
                data = _remove_digital_filter(dic, data)

    else:
        dic, datalist, normalized_dataset = _read_processed_data(
            f_procno,
            acqus_files,
            procs_files,
            proc_axis=bool(kwargs.get("proc_axis")),
            use_list=kwargs.get("use_list", False),
        )
        if isinstance(datalist, list):
            if datalist[0].ndim == 2:
                if len(datalist) != 4:
                    raise NotImplementedError(
                        "TopSpin 2D pdata requires all four components"
                    )
                processed_components = datalist
                data = np.array(datalist[0], dtype=float, copy=True)

            elif datalist[0].ndim == 1:
                # make complex
                data, dataI = datalist
                data = data + dataI * 1.0j

            else:
                return None
        else:
            data = datalist

    # we now make some rearrangement of the dic to have something more user-friendly
    # we assume that all experiments have similar (important) parameters so that the experiments are compatibles

    meta = Meta()  # This is the parameter dictionary
    if interrupted is not None:
        meta.interrupted_states_tppi = interrupted
    datatype = path.name.upper() if not processed else f"{data.ndim}D"

    keys = sorted(dic.keys())

    # we need the ndim of the data
    normalized_fid = (
        normalized_dataset is not None and not processed and path.name == "fid"
    )
    normalized_ser = (
        normalized_dataset is not None and not processed and path.name == "ser"
    )
    parmode = int(dic["acqus"].get("PARMODE", data.ndim - 1))
    if parmode + 1 != data.ndim:
        raise KeyError(
            f"The NMR data were not read properly as the PARMODE+1 parameter ({parmode + 1}) doesn't fit"
            f" the actual number of dimensions ({data.ndim})",
        )

    if parmode >= 2:
        raise NotImplementedError(
            "TopSpin reader supports 1D and 2D NMR data only. "
            f"Received {parmode + 1}D data."
        )

    # read the acqu and proc
    valid_keys = list(zip(*nmr_valid_meta, strict=False))[0]
    keys_units = dict(nmr_valid_meta)

    for item in keys:
        if item[:4] in ["acqu", "proc"]:
            dim = parmode
            if len(item) > 4 and item[4] in ["2", "3"]:
                dim = parmode + 1 - int(item[4])

            for key in sorted(dic[item]):
                if key.startswith("_") or key.lower() not in valid_keys:
                    continue

                if (
                    datatype == "SER"
                    and item.startswith("proc")
                    and key.lower() in ("sw", "sw_h", "sfo1", "bf1", "fnmode")
                ):
                    continue

                value = dic[item][key]
                units = ur(keys_units[key.lower()]) if keys_units[key.lower()] else None

                if units is not None:
                    if type(value) in (float, int):
                        value = value * units  # make a quantity
                    elif (
                        isinstance(value, list)
                        and value
                        and isinstance(value[0], float | int)
                    ):
                        value = np.array(value) * units

                if key.lower() not in meta:
                    meta[key.lower()] = [None] * data.ndim

                with contextlib.suppress(TypeError, IndexError):
                    meta[key.lower()][dim] = value

        else:
            value = dic[item]
            if isinstance(value, bytes) and normalized_dataset is not None:
                value = normalized_dataset.meta.source_metadata[item]
            meta[item.lower()] = value

    # Warning: from now all parameter keys are lowercase.

    # correct some initial values

    meta.encoding = [0] * (parmode + 1)
    meta.iscomplex = [False] * (parmode + 1)

    if not processed:
        meta.isfreq = [False]
        if normalized_fid:
            meta.iscomplex = [True]
        else:
            meta.encoding[-1] = AQ_mod[meta.aq_mod[-1]]
            meta.iscomplex[-1] = meta.aq_mod[-1] > 0

    if datatype in ["SER"]:
        meta.isfreq.insert(0, False)

        indirect = dic.get("acqu2s", dic.get("acqu2", {}))
        fnmode = indirect.get("FnMODE", indirect.get("fnmode"))
        if fnmode is None and meta.fnmode is not None:
            fnmode = meta.fnmode[-2]
        if not _is_bruker_mode_integer(fnmode) or not 0 < fnmode < len(FnMODE):
            fnmode = None
            for parameters in (dic.get("proc2s", {}), dic.get("proc2", {})):
                mc2 = parameters.get("MC2", parameters.get("mc2"))
                if _is_bruker_mode_integer(mc2) and 0 <= mc2 < len(FnMODE) - 1:
                    fnmode = mc2 + 1
                    break
        quadrature = kwargs.get("quadrature")
        if quadrature is not None:
            requested = FnMODE.index(quadrature.upper())
            if fnmode not in (None, 0, requested):
                raise SpectroChemPyError(
                    "quadrature conflicts with the recorded TopSpin F1 mode"
                )
            fnmode = requested

        if fnmode is not None:
            if meta.fnmode is None:
                meta.fnmode = [None] * data.ndim
            meta.fnmode[-2] = fnmode
            mode = FnMODE[fnmode]
            meta.encoding[-2] = (
                f"UNVALIDATED:BRUKER-{mode}" if mode in ("TPPI", "QSEQ") else mode
            )
            meta.iscomplex[-2] = mode in ("STATES", "STATES-TPPI", "ECHO-ANTIECHO")
        else:
            meta.encoding[-2] = "UNVALIDATED:BRUKER-F1"

        if meta.encoding[-2].startswith("UNVALIDATED:"):
            _require_guarded_ser_core()

        if dic["acqus"].get("FnTYPE") == 2:
            _require_guarded_ser_core()
            meta.bruker_nus = _bruker_nus_schedule(
                f_expno,
                indirect,
                data.shape[0],
                paired=aligned_nus and meta.iscomplex[-2],
            )

    # correct TD, so it is the number of complex points, not the number of data
    # not for the last dimension which is already correct
    if normalized_fid:
        meta.tdeff = [normalized_dataset.meta.acquisition["acquired_points"]]
    else:
        meta.tdeff = meta.td[:]
    meta.td = list(data.shape)

    paired_ser = datatype == "SER" and meta.iscomplex[0]
    if paired_ser:
        if not normalized_ser:
            if data.shape[0] % 2:
                if aligned_nus:
                    raise SpectroChemPyError(
                        "Bruker NUS SER requires complete F1 pairs"
                    )
                raise ValueError("TopSpin States SER requires an even number of traces")
            meta.td[0] //= 2
    for axis in range(parmode + 1):
        if meta.iscomplex[axis] and not normalized_fid:
            meta.tdeff[axis] //= 2
    if aligned_nus:
        meta.tdeff[0] = meta.td[0]

    if normalized_fid:
        meta.sw_h = [normalized_dataset.meta.acquisition["spectral_width_hz"] * ur.Hz]
    else:
        stored_widths = meta.sw_h or [None] * (parmode + 1)
        meta.sw_h = [
            _acquisition_width(meta, axis, stored_widths[axis])
            for axis in range(parmode + 1)
        ]

    if processed:
        meta.si = list(data.shape)
        meta.isfreq = [True] * (parmode + 1)  # at least we assume this
        # phc0 is already populated from procs by the metadata loop above;
        # only initialise if missing (e.g. no procs file found).
        if not hasattr(meta, "phc0") or meta.phc0 is None:
            meta.phc0 = [0] * data.ndim

    # For multi-dimensional and already-processed direct-complex data we keep
    # the historical imported convention adjustment.  For raw 1D FIDs, however,
    # the public QSIM FFT path already applies the required conjugated Fourier
    # convention; conjugating the raw FID here would cancel that convention and
    # produce a spectrum inconsistent with the bundled TopSpin 1r reference.
    if not normalized_ser and meta.iscomplex[-1] and (processed or parmode > 0):
        data = np.conj(data * np.exp(np.pi * 1j / 2.0))

    # normalised amplitudes to ns=1 and rg=1
    def _norm(dat):
        meta.ns = meta.get(
            "ns",
            [1] * data.ndim,
        )  # sometimes these parameters are not present
        meta.rg = meta.get("rg", [1.0] * data.ndim)
        if normalized_dataset is not None:
            fac = 1.0
        elif processed:
            # TopSpin pdata amplitudes already carry the scan averaging.
            # Dividing them again by NS makes the treated vendor reference
            # artificially smaller than the spectrum reconstructed from the raw
            # FID with the public pipeline.
            fac = float(meta.rg[-1])
        else:
            fac = float(meta.ns[-1]) * float(meta.rg[-1])
        meta.rgold = [meta.rg[-1]]
        meta.rg[-1] = 1.0
        meta.nsold = [meta.ns[-1]]  # store the old value of NS
        meta.ns[-1] = 1
        if normalized_dataset is None and fac > 0:
            dat /= fac
        return dat

    data = _norm(data)

    # add some additional information in meta
    meta.expno = [int(expno) if str(expno).isdigit() else expno]

    # and the metadata (and make them readonly)
    meta.datatype = datatype
    meta.nmr_processing = _build_topspin_nmr_processing(dic)
    meta.pathname = str(path)

    # add two parameters needed for phasing
    meta.pivot = [0] * data.ndim
    meta.exptc = [0] * data.ndim

    # make the corresponding axis
    # debug_('Create coords...')
    coords = []
    axe_range = list(range(parmode + 1))

    use_list = kwargs.pop("use_list", False)
    proc_axis = bool(kwargs.get("proc_axis", False)) and processed
    if proc_axis and normalized_dataset is None:
        use_proc_axis = _validate_proc_axis(dic, data, parmode)
    else:
        use_proc_axis = [False] * (parmode + 1)

    for axis in axe_range:
        missing_f1_width = (
            datatype == "SER" and axis == 0 and not _positive_scalar(meta.sw_h[axis])
        )
        if missing_f1_width:
            _require_guarded_ser_core()
        if axis == 0 and meta.bruker_nus is not None:
            indices = meta.bruker_nus["indices"]
            if indices is None:
                coord = Coord.arange(meta.td[axis], title="Stored F1 position")
            elif missing_f1_width:
                coord = Coord(indices, title="F1 increment index")
            else:
                dw = (1.0 / meta.sw_h[axis]).to("us")
                coord = Coord(np.asarray(indices) * dw, title="F1 acquisition time")
            coord.meta["bruker_nus"] = True
            coords.append(coord)
        elif parmode > 0 and use_list and axis == 0:
            # we use the vd or other list to make the axis
            # this is useful for pseudo 2D data such as relaxation, etc...
            if not isinstance(use_list, str):
                use_list = "vdlist"
            use_list = f_expno / use_list
            try:
                with open(use_list) as f:
                    vd = [float(val) for val in f.readlines()]
            except (FileNotFoundError, ValueError) as exc:
                warning_(
                    f"Could not read use_list file {use_list}: {exc}", stacklevel=2
                )
                vd = []
            coord = Coord(vd, title="time", units="s")
            coord.meta["bruker_delay_list"] = True
            if missing_f1_width:
                coord.meta["bruker_f1_width_missing"] = True
            coords.append(coord)

        elif not meta.isfreq[axis]:
            if normalized_dataset is not None:
                continue
            width = meta.sw_h[axis]
            if missing_f1_width:
                coord = Coord.arange(meta.td[axis], title="F1 increment index")
                coord.meta["bruker_f1_width_missing"] = True
                coords.append(coord)
                continue
            dw = (1.0 / width).to("us")
            coordpoints = np.arange(meta.td[axis])
            coord = Coord(
                coordpoints * dw,
                title=f"F{axis + 1} acquisition time",
            )

            frequency = meta.sfo1[axis] if meta.sfo1 is not None else None
            if _positive_scalar(frequency):
                coord.meta["acquisition_frequency"] = frequency
            coords.append(coord)
        else:
            size = meta.si[axis]
            sw_p_val = meta.sw_p[axis] if meta.sw_p is not None else None
            offset_val = meta.get("offset", [None] * data.ndim)[axis]
            sf_val = meta.sf[axis]

            if normalized_dataset is not None and proc_axis:
                coord = normalized_dataset.coordset[
                    ("y", "x")[axis] if parmode else "x"
                ]
            elif (
                use_proc_axis[axis]
                and sw_p_val is not None
                and offset_val is not None
                and sf_val is not None
            ):
                step = float(sw_p_val) / float(sf_val.m)
                coordpoints = np.arange(size) * (-step / size) + float(offset_val)
                coord = Coord(coordpoints, units="ppm")
            else:
                sfo1 = meta.sfo1[axis]
                center = sfo1 - meta.sf[axis]
                coordpoints = descending_fft_grid(size, meta.sw_h[axis], center)
                if normalized_dataset is not None:
                    # Preserve the normalized reference metadata and data array.
                    dim = ("y", "x")[axis] if parmode else "x"
                    coord = normalized_dataset.coordset[dim]
                    coord.data = coordpoints.to("Hz").m / sfo1.to("MHz").m
                else:
                    coord = Coord(coordpoints, rounding=False, sigdigits=15)
                    coord.meta["acquisition_frequency"] = sfo1
                    coord.ito("ppm")

            if normalized_dataset is None:
                coord.meta["acquisition_frequency"] = meta.sfo1[axis]
            if meta.nuc1 is not None:
                nuc1 = meta.nuc1[axis]
                regex = r"([^a-zA-Z]+)([a-zA-Z]+)"
                m = re.match(regex, nuc1)
                if m is not None:
                    mass = m[1]
                    name = m[2]
                    nucleus = "^{" + mass + "}" + name
                else:
                    nucleus = nuc1
            else:
                nucleus = ""
            coord.title = rf"$\delta\ {nucleus}$"
            coords.append(coord)

    if (paired_ser and not normalized_ser) or processed_components is not None:
        meta.acquisition_encoding = tuple(meta.encoding)
        if paired_ser:
            channels = pair_traces(data)
            meta.encoding[0] = "PENDING-F2:" + meta.encoding[0]
            labels = ("branch_0", "branch_1")
            stage = "acquisition"
            profile = "bruker-states-trace-pairs"
        else:
            rr, ri, ir, ii = processed_components
            gain = float(meta.rgold[-1])
            gain = gain if gain > 0 else 1.0
            channels = np.stack([rr + 1j * ir, ri + 1j * ii]) / gain
            labels = ("S_R", "S_I")
            stage = "spectrum"
            profile = "bruker-pdata-components"
        set_channel_data(
            dataset, channels, coords, meta, labels=labels, stage=stage, profile=profile
        )
    elif normalized_dataset is not None:
        dataset = normalized_dataset
        if processed and dataset.ndim == 3:
            dataset.meta.acquisition_encoding = tuple(meta.encoding)
            dataset.meta.storage_profile = "bruker-pdata-components"
        if paired_ser or (processed and dataset.ndim == 3):
            pad_channel_metadata(meta)
        for key, value in meta.items():
            if key not in dataset.meta and not (normalized_fid and key == "encoding"):
                dataset.meta[key] = value
    else:
        dataset.data = data
        dataset.meta.update(meta)
        dataset.set_coordset(*tuple(coords))
    if normalized_ser:
        from ._metadata import complete_states_metadata

        complete_states_metadata(dataset)
        from ..processing.topspin_xfb import capture_xfb_plan  # noqa: PLC0415

        profile = dataset.meta.nmr_processing.get("vendor_profile")
        if profile is not None:
            plan = capture_xfb_plan(dataset)
            if plan is not None:
                profile["xfb_plan"] = plan
    dataset.meta.readonly = True

    dataset.units = "count"
    dataset.title = "intensity"
    apply_reader_metadata_options(dataset, kwargs, default_origin="topspin")
    dataset.name = f"{f_name.name} expno:{expno} procno:{procno} ({datatype})"
    dataset.filename = f_name
    if dataset.meta.date is not None:
        with contextlib.suppress(ValueError, OSError, TypeError, OverflowError):
            dataset.acquisition_date = datetime.fromtimestamp(dataset.meta.date[-1])

    dataset.history = (
        f"Imported TopSpin dataset {f_name.name} "
        f"(expno={expno}, procno={procno}, {datatype})"
    )

    return dataset
