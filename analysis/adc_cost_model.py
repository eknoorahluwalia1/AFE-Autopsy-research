"""Relative single-channel ADC cost proxies for the PTB-XL AFE sweeps."""

from __future__ import annotations


REFERENCE_BITS = 16
REFERENCE_SAMPLE_RATE_HZ = 500


def adc_cost_proxies(adc_bits: int, sample_rate_hz: int) -> dict[str, float | int]:
    """Return throughput and energy indices normalized to 16 bits at 500 Hz.

    ``bit_rate_bps`` is the exact output bit rate for one channel (bits × samples/s).
    The relative energy index assumes conversion energy doubles with each added ADC
    bit and scales linearly with sample rate. That is a sensitivity model, not a
    measured ADC power estimate or a hardware bill of materials.
    """
    if isinstance(adc_bits, bool) or not isinstance(adc_bits, int) or adc_bits < 1:
        raise ValueError("adc_bits must be a positive integer")
    if (
        isinstance(sample_rate_hz, bool)
        or not isinstance(sample_rate_hz, int)
        or sample_rate_hz < 1
    ):
        raise ValueError("sample_rate_hz must be a positive integer")

    bit_rate_bps = adc_bits * sample_rate_hz
    reference_bit_rate_bps = REFERENCE_BITS * REFERENCE_SAMPLE_RATE_HZ
    bit_rate_index = bit_rate_bps / reference_bit_rate_bps
    energy_index = (sample_rate_hz / REFERENCE_SAMPLE_RATE_HZ) * 2 ** (
        adc_bits - REFERENCE_BITS
    )
    return {
        "bit_rate_bps": bit_rate_bps,
        "bit_rate_index": bit_rate_index,
        "relative_energy_index": energy_index,
    }


def pareto_frontier(points: list[dict], metric: str, cost_key: str) -> set[int]:
    """Return point indexes not dominated on one cost proxy and a higher score."""
    frontier = set()
    for candidate_index, candidate in enumerate(points):
        candidate_score = candidate[metric]["mean"]
        candidate_cost = candidate[cost_key]
        if candidate_score is None:
            continue
        dominated = any(
            other_index != candidate_index
            and other[metric]["mean"] is not None
            and other[cost_key] <= candidate_cost
            and other[metric]["mean"] >= candidate_score
            and (
                other[cost_key] < candidate_cost
                or other[metric]["mean"] > candidate_score
            )
            for other_index, other in enumerate(points)
        )
        if not dominated:
            frontier.add(candidate_index)
    return frontier
