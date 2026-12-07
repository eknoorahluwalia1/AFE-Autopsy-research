"""Build a resumable single-lead PTB-XL signal cache on a CPU node."""

from __future__ import annotations

import argparse
from pathlib import Path

from data.ptbxl import load_ptbxl


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data_dir", type=Path, help="PTB-XL 1.0.3 dataset directory")
    parser.add_argument("--cache-dir", type=Path, required=True)
    parser.add_argument("--lead", default="II")
    parser.add_argument("--sampling-rate", type=int, default=500)
    parser.add_argument("--duration-seconds", type=float, default=10.0)
    args = parser.parse_args()

    data = load_ptbxl(
        args.data_dir,
        args.lead,
        args.sampling_rate,
        args.duration_seconds,
        cache_dir=args.cache_dir,
        cache_mode="build",
    )
    print(
        f"Prepared PTB-XL signal cache with {len(data.signals_v)} labeled records "
        f"under {args.cache_dir}"
    )


if __name__ == "__main__":
    main()
