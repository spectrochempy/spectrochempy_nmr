"""Bin coordinates for centered NMR Fourier spectra."""

import numpy as np


def descending_fft_grid(size, width, center):
    """Return FFT bin coordinates with the carrier at index ``size // 2``."""
    return center + (size // 2 - np.arange(size)) * (width / size)
