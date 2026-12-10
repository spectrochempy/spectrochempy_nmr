"""
Inspect an automatic phase correction
======================================

Display the correction angles and solver diagnostics directly, then inspect
its effect on the spectrum. This synthetic example needs no downloaded data.
"""

import numpy as np

import spectrochempy as scp

# Construct an analytic complex Lorentzian reference with NumPy: the public
# real line-shape helpers do not supply its dispersive channel.
x = scp.Coord.linspace(-400, 623, 1024, units="Hz", title="Frequency")
line = 1 / (1 + 1j * x.data / 9)
spectrum = scp.NDDataset(
    line * np.exp(1j * np.deg2rad(37)), coordset=[x], name="Synthetic spectrum"
)

# %%
# Estimate a zero-order correction from one isolated positive peak. Reference
# windows use half-open sample indices, not physical coordinates.
result = scp.nmr.autophase(spectrum, method="dispa", references=[(380, 421, 1)])
result

# %%
# Expand Outputs and Diagnostics for availability and solver details.
# Full-precision angles remain in ``result.estimate``; inspect the complex
# output through ``result.phased``. No baseline was requested in this call.
# Solver convergence alone does not establish that the phase is appropriate.
if not result.estimate.success:
    raise RuntimeError(result.estimate.message)
_ = scp.plot_multiple(
    [spectrum.real, result.phased.real],
    labels=["Before", "After phase correction"],
    title="Inspect the real spectrum",
)

# %%
# For an estimate without applying it, use ``apply=False``. The output entries
# then say "Not produced" while the correction angles remain available.
diagnostic = scp.nmr.autophase(
    spectrum, method="dispa", references=[(380, 421, 1)], apply=False
)
diagnostic

# %%

# sphinx_gallery_start_ignore
if __name__ == "__main__":
    scp.show()
# sphinx_gallery_end_ignore
