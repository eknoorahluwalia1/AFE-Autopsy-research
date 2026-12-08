"""The full simulated signal chain.

Clean ECG -> electrode/skin -> mains + common-mode -> instrumentation amp ->
analog high-pass -> anti-alias low-pass -> sampling -> ADC quantizer.
The optional digital denoiser and the classifier live in ``models/``.

Analog and DSP agree on this one interface. ML consumes whatever it outputs.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field

import numpy as np
from scipy import signal

from .adc import quantize
from .amp import instrumentation_amp
from .electrode import inject_mains, mains_to_differential
from .filters import apply_sos, design_butter_sos, resample


@dataclass(frozen=True)
class AFEConfig:
    """One point in the sweep. Defaults are a near-ideal chain (see tests)."""

    analog_fs: float = 1000.0  # dense grid standing in for continuous time
    gain: float = 1.0
    cmrr_db: float = 120.0
    noise_uvrms: float = 0.0
    mains_amp_v: float = 0.0
    mains_hz: float = 60.0
    z_a_ohm: float = 1e3
    z_b_ohm: float = 1e3
    hp_cutoff_hz: float | None = None  # None switches the stage off
    hp_order: int = 1
    lp_cutoff_hz: float | None = None  # None switches the stage off
    lp_order: int = 2
    fs_out: float = 500.0
    adc_bits: int = 16
    full_scale_v: float = 5e-3  # input-referred, mV-scale ECG
    seed: int = 0

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass(frozen=True)
class ChainFilters:
    """Designed analog filters, SOS form, on the ``analog_fs`` grid.

    Kept separate from filtering so frequency responses can be checked
    against the design (PLAN.md, simulator validation) without running signal.
    """

    fs: float
    highpass: np.ndarray | None
    lowpass: np.ndarray | None

    def cascade(self) -> np.ndarray | None:
        """All active sections stacked into one SOS array (order-independent for LTI)."""
        parts = [s for s in (self.highpass, self.lowpass) if s is not None]
        return np.vstack(parts) if parts else None


@dataclass
class ChainResult:
    """Output of :func:`run_chain_stages`: final samples plus named taps."""

    output: np.ndarray
    fs_out: float
    stages: dict[str, np.ndarray] = field(default_factory=dict)
    clipped_fraction: float = 0.0


STAGES = ("input", "electrode", "amp", "highpass", "lowpass", "sampled", "adc")


def design_filters(cfg: AFEConfig) -> ChainFilters:
    """Build the Butterworth SOS for every enabled analog filter in ``cfg``."""
    hp = lp = None
    if cfg.hp_cutoff_hz is not None:
        hp = design_butter_sos(cfg.hp_order, cfg.hp_cutoff_hz, cfg.analog_fs, "highpass")
    if cfg.lp_cutoff_hz is not None:
        lp = design_butter_sos(cfg.lp_order, cfg.lp_cutoff_hz, cfg.analog_fs, "lowpass")
    return ChainFilters(cfg.analog_fs, hp, lp)


def frequency_response(cfg: AFEConfig, freqs_hz: np.ndarray) -> np.ndarray:
    """Complex response of the analog filter cascade at ``freqs_hz`` (gain excluded)."""
    sos = design_filters(cfg).cascade()
    if sos is None:
        return np.ones(len(freqs_hz), dtype=complex)
    _, h = signal.sosfreqz(sos, worN=np.asarray(freqs_hz, float), fs=cfg.analog_fs)
    return h


def run_chain_stages(
    ecg_v: np.ndarray, cfg: AFEConfig, keep: tuple[str, ...] = ()
) -> ChainResult:
    """Run the chain and keep intermediate signals named in ``keep`` (see ``STAGES``).

    Taps before ``sampled`` are on the ``analog_fs`` grid; later ones on ``fs_out``.
    """
    unknown = set(keep) - set(STAGES)
    if unknown:
        raise ValueError(f"unknown stages {sorted(unknown)}; choose from {STAGES}")
    taps: dict[str, np.ndarray] = {}

    def tap(name: str, x: np.ndarray) -> np.ndarray:
        if name in keep:
            taps[name] = x.copy()
        return x

    rng = np.random.default_rng(cfg.seed)
    n = len(ecg_v)
    tap("input", ecg_v)

    cm = inject_mains(n, cfg.analog_fs, cfg.mains_amp_v, cfg.mains_hz)
    diff = tap("electrode", ecg_v + mains_to_differential(cm, cfg.z_a_ohm, cfg.z_b_ohm))
    x = tap("amp", instrumentation_amp(diff, cm, cfg.gain, cfg.cmrr_db, cfg.noise_uvrms, rng))

    filt = design_filters(cfg)
    if filt.highpass is not None:
        x = apply_sos(filt.highpass, x)
    tap("highpass", x)
    if filt.lowpass is not None:
        x = apply_sos(filt.lowpass, x)
    tap("lowpass", x)

    x = tap("sampled", resample(x, cfg.analog_fs, cfg.fs_out))
    adc_full_scale = cfg.full_scale_v * cfg.gain
    upper_limit = adc_full_scale - 2 * adc_full_scale / (2**cfg.adc_bits)
    clipped_fraction = float(
        np.mean((x < -adc_full_scale) | (x >= upper_limit))
    )
    out = tap("adc", quantize(x, cfg.adc_bits, adc_full_scale))
    return ChainResult(out, cfg.fs_out, taps, clipped_fraction)


def run_chain(ecg_v: np.ndarray, cfg: AFEConfig) -> np.ndarray:
    """Push a clean ECG (volts, sampled at ``cfg.analog_fs``) through the AFE."""
    return run_chain_stages(ecg_v, cfg).output
