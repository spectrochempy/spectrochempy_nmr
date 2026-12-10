"""
Construct synthetic complex profiles
====================================

Choose a profile directly through the NMR plugin, then apply a phase rotation
separately. These synthetic spectra require a Core build providing the
corresponding ``complex_*`` helpers and need no downloaded data.
"""

# %%
import spectrochempy as scp

x = scp.Coord.linspace(-5, 5, 401, units="Hz", title="Frequency")
options = {"center": 0, "height": 1, "signal_unit": "dimensionless"}
gaussian = scp.nmr.gaussian(x, fwhm=2, **options)
voigt = scp.nmr.voigt(x, sigma=0.6, gamma=0.4, **options)
pseudovoigt = scp.nmr.pseudovoigt(x, fwhm=2, gaussian_fraction=0.35, **options)

# %%
# Heights and widths describe the real absorption before rotation. The
# pseudo-Voigt uses a Gaussian area fraction and a common FWHM; Voigt uses
# separate Gaussian and Lorentzian widths.

_ = scp.plot_multiple(
    [gaussian.real, voigt.real, pseudovoigt.real],
    labels=["Gaussian", "Voigt", "Pseudo-Voigt"],
    method="pen",
    legend=True,
    title="Compare synthetic absorption profiles",
)

# %%
# Every helper provides a synthetic zero phase reference. Rotate explicitly
# with ``pk``; the original spectrum remains unchanged. The dispersion sign
# is explicit and is not inferred from acquisition settings or grid order.

rotated = voigt.pk(phc0=30)
_ = scp.plot_multiple(
    [voigt.real, rotated.real, rotated.imag],
    labels=["Original absorption", "Rotated real", "Rotated imaginary"],
    method="pen",
    legend=True,
    title="Apply a separate phase rotation",
)

# %%

# sphinx_gallery_start_ignore
if __name__ == "__main__":
    scp.show()
# sphinx_gallery_end_ignore
