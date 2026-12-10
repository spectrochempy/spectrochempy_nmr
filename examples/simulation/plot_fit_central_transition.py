"""
Fit a quadrupolar powder line shape with PULSAR
=================================================

Fit a synthetic spin-5/2 central transition with
``scp.nmr.CentralTransitionModel`` and named parameters. Requires NMR
0.8.0rc1 and Core 1.5.0rc1 or later; see the
:doc:`candidate installation </getting_started/installation>`.
Compare the fit with the input and inspect the residuals.
See the `PULSAR tutorial
<https://www.spectrochempy.fr/projects/nmr/latest/userguide/pulsar.html>`__ for the frequency grid conventions.
"""

import spectrochempy as scp
from spectrochempy.nmr import pulsar

# %%
# Generate a synthetic spectrum with Gaussian broadening. PULSAR reports
# the left edges of its bins. The fit compares intensities at bin centers.
simulation = dict(
    spin=2.5,
    larmor_hz=100e6,
    spectral_width_hz=20e3,
    spinning_hz=8e3,
    points=4096,
    accuracy=8,
)
simulated = pulsar.simulate_central_transition(
    cq_hz=2.6e6, eta=0.55, shift_hz=725, **simulation
)
half_bin = (simulated.x[1] - simulated.x[0]) / 2
observed = pulsar.broaden(simulated, gaussian_fwhm_hz=115)
observed.set_coordset(x=simulated.x + half_bin)
observed = observed[-4000.0:3500.0]

# %%
# Keep the simulation settings fixed. The model handles bin centres and
# interpolation onto the observation grid. This numerical parameter contract
# expects frequency offsets, Cq and FWHM in Hz; no units are inferred.
# Leave ``result`` as the last expression to show its rich summary and
# parameter table. The table marks units as undeclared for this numerical model.
model = scp.nmr.CentralTransitionModel(**simulation, prefix="al_")
params = model.make_params(
    al_ampl=scp.Parameter(1, min=0, max=3),
    al_cq=scp.Parameter(2.5e6, min=2e6, max=3e6),
    al_eta=scp.Parameter(0.5, min=0.05, max=0.95),
    al_shift=scp.Parameter(680, min=0, max=1500),
    al_fwhm=scp.Parameter(100, min=30, max=220),
)
fit = scp.Optimize(
    model=model,
    params=params,
    bounds_mode="native",
    method="least_squares",
)
result = fit.fit(observed).result
result

# %%
# Convert copies for display; the fitted data and result remain in Hz.
# Use one figure with the fit above the residuals and a shared frequency axis.
displayed = [observed, result.fitted.squeeze(), result.residuals.squeeze()]
displayed = [dataset.copy() for dataset in displayed]
for dataset in displayed:
    dataset.x.ito("kHz")

axes = scp.multiplot(
    [displayed[0], displayed[2]],
    nrow=2,
    ncol=1,
    sharex=True,
    height_ratios=[3, 1],
    labels=["Central-transition fit", "Measured minus fitted"],
    method="pen",
    figsize=(8, 6),
    xlim=(-4, 3.5),
    panel_kwargs=[
        {"ylabel": "Intensity per bin", "label": "Simulated input"},
        {"ylabel": "Residual"},
    ],
    show=False,
)
_ = displayed[1].plot(
    ax=axes[0],
    clear=False,
    label="Fit",
    ls="--",
    ylabel="Intensity per bin",
    show=False,
)
axes[0].tick_params(axis="x", labelbottom=False)
_ = axes[0].legend()

# %%
# Read adjusted values from ``result.params``; ``params`` retains the initial
# declarations. Cq, eta, shift and FWHM should be close to 2.6e6 Hz, 0.55,
# 725 Hz and 115 Hz. Small differences reflect binning and interpolation.
# This noiseless, same-simulator check demonstrates the
# workflow, not experimental precision or a unique physical interpretation.
# ``ampl`` multiplies simulator bin intensities; it is not a continuous area
# or a population. Keep the simulation window and bin count fixed when comparing
# amplitudes. Inspect residuals and vary starts, powder accuracy, resolution
# and sideband coverage before interpreting an experimental fit.
# See :doc:`/reference/fitting` for explicit units and additive site models.

# %%

# sphinx_gallery_start_ignore
if __name__ == "__main__":
    scp.show()
# sphinx_gallery_end_ignore
