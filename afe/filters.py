"""Analog high-pass, anti-alias low-pass, and sampling.

Analog filters are approximated with Butterworth designs applied on a dense
"analog" grid, then resampled to the ADC rate.
"""

from __future__ import annotations

import numpy as np
from scipy import signal


def design_butter_sos(order: int, cutoff_hz: float, fs: float, btype: str) -> np.ndarray:
    """Butterworth design in second-order sections, shape ``(n_sections, 6)``.

    ``scipy.signal.butter(..., output="sos")`` goes through ``iirfilter``:
    analog prototype ``buttap(N)`` (poles on the unit circle, no zeros),
    pre-warp ``2*fs*tan(pi*Wn/fs)`` so the -3 dB point lands exactly on
    ``cutoff_hz`` after the bilinear map, ``lp2lp_zpk``/``lp2hp_zpk``,
    ``bilinear_zpk``, then ``zpk2sos`` to pair poles/zeros into biquads.
    SOS avoids the coefficient blow-up of ``ba`` form for very low cutoffs
    (0.05 Hz high-pass on a 1 kHz grid), which is why the chain uses it.
    """
    if not 0 < cutoff_hz < fs / 2:
        raise ValueError(f"cutoff must be in (0, fs/2={fs / 2}), got {cutoff_hz}")
    return signal.butter(order, cutoff_hz, btype=btype, fs=fs, output="sos")


def apply_sos(sos: np.ndarray, x: np.ndarray) -> np.ndarray:
    """Causal filtering from rest (zero initial state), as in hardware at power-on."""
    return signal.sosfilt(sos, x)


def highpass(x: np.ndarray, fs: float, cutoff_hz: float, order: int = 1) -> np.ndarray:
    """High-pass filter (0.05 to 1 Hz in the sweep). Causal, as in hardware."""
    return apply_sos(design_butter_sos(order, cutoff_hz, fs, "highpass"), x)


def lowpass(x: np.ndarray, fs: float, cutoff_hz: float, order: int = 2) -> np.ndarray:
    """Anti-alias low-pass (40 to 150 Hz, order 1 to 4)."""
    return apply_sos(design_butter_sos(order, cutoff_hz, fs, "lowpass"), x)


def resample(x: np.ndarray, fs_in: float, fs_out: float) -> np.ndarray:
    """Sample the analog signal at ``fs_out`` (linear interpolation, no extra filtering)."""
    if fs_out > fs_in:
        raise ValueError("fs_out must not exceed the analog grid rate")
    n_out = int(np.floor(len(x) * fs_out / fs_in))
    t_in = np.arange(len(x)) / fs_in
    t_out = np.arange(n_out) / fs_out
    return np.interp(t_out, t_in, x)
