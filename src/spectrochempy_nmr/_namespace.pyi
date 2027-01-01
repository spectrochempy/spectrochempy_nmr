# ======================================================================================
# Copyright (©) 2014-2027 Laboratoire Catalyse et Spectrochimie (LCS), Caen, France.
# CeCILL-B FREE SOFTWARE LICENSE AGREEMENT
# See full LICENSE agreement in the root directory.
# ======================================================================================
"""Static interface for the NMR plugin namespace exposed by SpectroChemPy."""

from typing import Any

from spectrochempy import NDDataset, ScpObjectList

from . import NMRPlugin as NMRPlugin
from . import czjzek as czjzek
from . import mqmas_inversion as mqmas_inversion
from . import pulsar as pulsar
from ._csdf import read_csdf as read_csdf
from ._csdf import write_csdf as write_csdf
from .czjzek import CzjzekDistribution as CzjzekDistribution
from .czjzek import CzjzekSamples as CzjzekSamples
from .czjzek import simulate_czjzek as simulate_czjzek
from .czjzek_fit import CzjzekFitResult as CzjzekFitResult
from .czjzek_fit import CzjzekFitStage as CzjzekFitStage
from .czjzek_fit import fit_czjzek as fit_czjzek
from .czjzek_library import CzjzekRFLibrary as CzjzekRFLibrary
from .diffusion import Diffusion as Diffusion
from .diffusion import DiffusionFit as DiffusionFit
from .diffusion import DOSYResult as DOSYResult
from .experiment import Experiment as Experiment
from .fitting import CentralTransitionModel as CentralTransitionModel
from .interop import from_interop as from_interop
from .isotopes import Isotope as Isotope
from .jcamp import write_jcamp as write_jcamp
from .processing.agilent_reference import reference_agilent_1d as reference_agilent_1d
from .processing.autophase import autophase as autophase
from .processing.interop_reference import reference_interop_1d as reference_interop_1d
from .processing.jeol_cosy import (
    process_jeol_cosy_magnitude as process_jeol_cosy_magnitude,
)
from .profiles import gaussian as gaussian
from .profiles import lorentzian as lorentzian
from .profiles import pseudovoigt as pseudovoigt
from .profiles import voigt as voigt
from .readers.multiplex_spam import read_multiplex_spam as read_multiplex_spam
from .readers.read_agilent import read_agilent as read_agilent
from .readers.read_agilent_interop import read_agilent_interop as read_agilent_interop
from .readers.read_jeol import read_jeol as read_jeol
from .readers.read_simpson import read_simpson as read_simpson
from .readers.read_topspin import read_topspin as read_topspin
from .readers.stmas import read_stmas as read_stmas
from .units import set_nmr_context as set_nmr_context

apk = autophase

def read(*paths: object, **kwargs: Any) -> NDDataset | ScpObjectList | None: ...
