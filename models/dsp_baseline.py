"""Pan-Tompkins-style QRS detection and beat-level ECG features."""

from __future__ import annotations

import numpy as np
from scipy.signal import butter, find_peaks, sosfiltfilt


def _detect_with_filtered_signal(
    ecg: np.ndarray,
    fs: float,
    *,
    low_hz: float,
    high_hz: float,
    integration_window_ms: float,
    refractory_period_ms: float,
) -> tuple[np.ndarray, np.ndarray]:
    signal = np.asarray(ecg, dtype=np.float64)
    if signal.ndim != 1:
        raise ValueError("ecg must be a one-dimensional signal")
    if not np.isfinite(signal).all():
        raise ValueError("ecg must contain only finite values")
    if not np.isfinite(fs) or fs <= 0:
        raise ValueError("fs must be a positive sampling rate")
    if len(signal) < max(8, int(round(0.5 * fs))):
        raise ValueError("ecg must contain at least half a second of samples")
    if not 0 < low_hz < high_hz < fs / 2:
        raise ValueError("QRS band-pass cutoffs must be positive and below Nyquist")
    if integration_window_ms <= 0 or refractory_period_ms <= 0:
        raise ValueError("integration and refractory durations must be positive")

    # The original detector uses a causal filter chain. This offline baseline uses
    # a zero-phase Butterworth band-pass so detected beats can be aligned directly.
    sos = butter(2, [low_hz, high_hz], btype="bandpass", fs=fs, output="sos")
    filtered = sosfiltfilt(sos, signal)

    # Five-point derivative, squaring, and a moving-window integrator are the
    # energy path used by Pan-Tompkins-style QRS detectors.
    derivative_kernel = np.asarray([-1.0, -2.0, 0.0, 2.0, 1.0])
    derivative = np.convolve(filtered, derivative_kernel, mode="same") * (fs / 8.0)
    squared = derivative * derivative
    integration_samples = max(1, int(round(fs * integration_window_ms / 1000.0)))
    integrated = np.convolve(
        squared, np.ones(integration_samples, dtype=np.float64) / integration_samples,
        mode="same",
    )

    refractory_samples = max(1, int(round(fs * refractory_period_ms / 1000.0)))
    candidate_peaks, _ = find_peaks(integrated, distance=refractory_samples)
    edge_samples = max(1, int(round(0.2 * fs)))
    candidate_peaks = candidate_peaks[
        (candidate_peaks >= edge_samples) & (candidate_peaks < len(signal) - edge_samples)
    ]
    if candidate_peaks.size == 0:
        return np.empty(0, dtype=np.int32), filtered

    warmup = integrated[: min(len(integrated), max(edge_samples * 10, integration_samples))]
    noise_level = float(np.median(warmup))
    signal_level = float(np.quantile(warmup, 0.99))
    if signal_level <= noise_level + np.finfo(np.float64).eps:
        signal_level = float(np.max(integrated))
    if signal_level <= noise_level + np.finfo(np.float64).eps:
        return np.empty(0, dtype=np.int32), filtered

    accepted: list[int] = []
    for candidate in candidate_peaks:
        amplitude = float(integrated[candidate])
        threshold = noise_level + 0.25 * (signal_level - noise_level)
        if amplitude >= threshold:
            accepted.append(int(candidate))
            signal_level = 0.125 * amplitude + 0.875 * signal_level
        else:
            noise_level = 0.125 * amplitude + 0.875 * noise_level

    # A robust fallback keeps low-amplitude but non-flat recordings usable when
    # the first two seconds do not contain a representative beat.
    if not accepted:
        threshold = noise_level + 0.10 * (signal_level - noise_level)
        accepted = [
            int(candidate)
            for candidate in candidate_peaks
            if integrated[candidate] >= threshold
        ]

    localization_radius = max(1, int(round(0.12 * fs)))
    r_peaks: list[int] = []
    for candidate in accepted:
        start = max(0, candidate - localization_radius)
        stop = min(len(filtered), candidate + localization_radius + 1)
        r_peak = start + int(np.argmax(np.abs(filtered[start:stop])))
        if r_peaks and r_peak - r_peaks[-1] < refractory_samples:
            if abs(filtered[r_peak]) > abs(filtered[r_peaks[-1]]):
                r_peaks[-1] = r_peak
        else:
            r_peaks.append(r_peak)

    return np.asarray(r_peaks, dtype=np.int32), filtered


def pan_tompkins(
    ecg: np.ndarray,
    fs: float,
    *,
    low_hz: float = 5.0,
    high_hz: float = 18.0,
    integration_window_ms: float = 150.0,
    refractory_period_ms: float = 200.0,
) -> np.ndarray:
    """Return R-peak sample indices from a single-lead ECG recording.

    The detector uses a band-pass, derivative, squaring, moving-window
    integration, and adaptive signal/noise thresholds. It is intended for the
    project's offline baseline, not as a real-time clinical detector.
    """
    peaks, _ = _detect_with_filtered_signal(
        ecg,
        fs,
        low_hz=low_hz,
        high_hz=high_hz,
        integration_window_ms=integration_window_ms,
        refractory_period_ms=refractory_period_ms,
    )
    return peaks


def feature_names(morphology_points: int = 61) -> list[str]:
    """Return the fixed order used by :func:`handcrafted_features`."""
    if morphology_points < 2:
        raise ValueError("morphology_points must be at least 2")
    names = [
        "r_peak_count",
        "valid_beat_count",
        "rr_interval_count",
        "rr_mean_s",
        "rr_median_s",
        "rr_std_s",
        "rr_iqr_s",
        "rr_p10_s",
        "rr_p90_s",
        "heart_rate_bpm",
        "r_amplitude_median_mv",
        "r_amplitude_iqr_mv",
        "qrs_width_median_ms",
        "qrs_width_iqr_ms",
        "st_80ms_median_mv",
        "st_120ms_median_mv",
        "t_300ms_median_mv",
    ]
    names.extend(f"beat_median_{index:02d}" for index in range(morphology_points))
    names.extend(f"beat_iqr_{index:02d}" for index in range(morphology_points))
    return names


def handcrafted_features(
    ecg: np.ndarray,
    fs: float,
    *,
    low_hz: float = 5.0,
    high_hz: float = 18.0,
    integration_window_ms: float = 150.0,
    refractory_period_ms: float = 200.0,
    pre_seconds: float = 0.2,
    post_seconds: float = 0.4,
    morphology_points: int = 61,
) -> np.ndarray:
    """Extract RR, amplitude, QRS/ST, and R-aligned beat-template features.

    Signals are supplied in volts, as returned by ``load_ptbxl``. Amplitude
    features are converted to millivolts to match the neural baseline's input
    scale. Beat templates are baseline-corrected and summarized by their median
    and interquartile range within each recording.
    """
    if pre_seconds <= 0 or post_seconds <= 0:
        raise ValueError("pre_seconds and post_seconds must be positive")
    names = feature_names(morphology_points)
    signal = np.asarray(ecg, dtype=np.float64) * 1000.0
    peaks, filtered = _detect_with_filtered_signal(
        signal,
        fs,
        low_hz=low_hz,
        high_hz=high_hz,
        integration_window_ms=integration_window_ms,
        refractory_period_ms=refractory_period_ms,
    )

    pre_samples = int(round(pre_seconds * fs))
    post_samples = int(round(post_seconds * fs))
    valid_peaks = peaks[
        (peaks >= pre_samples) & (peaks + post_samples < len(signal))
    ]
    rr_intervals = np.diff(peaks).astype(np.float64) / fs

    rr_values = (
        [
            float(np.mean(rr_intervals)),
            float(np.median(rr_intervals)),
            float(np.std(rr_intervals)),
            float(np.quantile(rr_intervals, 0.75) - np.quantile(rr_intervals, 0.25)),
            float(np.quantile(rr_intervals, 0.10)),
            float(np.quantile(rr_intervals, 0.90)),
            float(60.0 / np.median(rr_intervals)) if np.median(rr_intervals) > 0 else 0.0,
        ]
        if rr_intervals.size
        else [0.0] * 7
    )

    beat_templates: list[np.ndarray] = []
    r_amplitudes: list[float] = []
    qrs_widths_ms: list[float] = []
    st_80ms: list[float] = []
    st_120ms: list[float] = []
    t_300ms: list[float] = []
    relative_grid = np.linspace(-pre_seconds, post_seconds, morphology_points) * fs
    offsets = np.arange(-pre_samples, post_samples + 1, dtype=np.int64)
    baseline_offsets = offsets[
        (offsets <= -max(1, int(round(0.1 * fs))))
        & (offsets >= -max(2, int(round(0.2 * fs))))
    ]
    if baseline_offsets.size == 0:
        baseline_offsets = offsets[offsets < 0]
    qrs_radius = max(1, int(round(0.12 * fs)))

    for peak in valid_peaks:
        baseline = float(np.median(signal[peak + baseline_offsets]))
        beat = signal[peak + offsets] - baseline
        beat_templates.append(np.interp(relative_grid, offsets, beat))
        r_amplitudes.append(float(signal[peak] - baseline))
        st_80ms.append(float(signal[min(len(signal) - 1, peak + round(0.08 * fs))] - baseline))
        st_120ms.append(float(signal[min(len(signal) - 1, peak + round(0.12 * fs))] - baseline))
        t_300ms.append(float(signal[min(len(signal) - 1, peak + round(0.30 * fs))] - baseline))

        start = max(0, int(peak) - qrs_radius)
        stop = min(len(filtered), int(peak) + qrs_radius + 1)
        local = np.abs(filtered[start:stop])
        amplitude = float(np.max(local)) if local.size else 0.0
        if amplitude <= np.finfo(np.float64).eps:
            qrs_widths_ms.append(0.0)
        else:
            threshold = 0.1 * amplitude
            center = int(peak) - start
            left = center
            right = center
            while left > 0 and local[left - 1] >= threshold:
                left -= 1
            while right + 1 < len(local) and local[right + 1] >= threshold:
                right += 1
            qrs_widths_ms.append(float((right - left + 1) * 1000.0 / fs))

    def _median_iqr(values: list[float]) -> tuple[float, float]:
        if not values:
            return 0.0, 0.0
        quantiles = np.quantile(values, [0.25, 0.5, 0.75])
        return float(quantiles[1]), float(quantiles[2] - quantiles[0])

    r_median, r_iqr = _median_iqr(r_amplitudes)
    qrs_median, qrs_iqr = _median_iqr(qrs_widths_ms)
    st_80_median, _ = _median_iqr(st_80ms)
    st_120_median, _ = _median_iqr(st_120ms)
    t_300_median, _ = _median_iqr(t_300ms)

    if beat_templates:
        templates = np.stack(beat_templates)
        morphology_median = np.median(templates, axis=0)
        morphology_iqr = np.quantile(templates, 0.75, axis=0) - np.quantile(
            templates, 0.25, axis=0
        )
    else:
        morphology_median = np.zeros(morphology_points, dtype=np.float64)
        morphology_iqr = np.zeros(morphology_points, dtype=np.float64)

    values = np.asarray(
        [
            float(len(peaks)),
            float(len(valid_peaks)),
            float(len(rr_intervals)),
            *rr_values,
            r_median,
            r_iqr,
            qrs_median,
            qrs_iqr,
            st_80_median,
            st_120_median,
            t_300_median,
            *morphology_median,
            *morphology_iqr,
        ],
        dtype=np.float32,
    )
    if values.size != len(names):
        raise RuntimeError("DSP feature vector length does not match its feature names")
    return values
