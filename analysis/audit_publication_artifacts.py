"""Check manuscript links and selected reported results against archived aggregates."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("."))
    args = parser.parse_args()
    root = args.root
    paper = root / "paper" / "manuscript.md"
    text = paper.read_text(encoding="utf-8")
    links = re.findall(r"!?\[[^\]]*\]\(([^)]+)\)", text)
    missing = [
        link for link in links
        if not link.startswith(("https://", "http://", "#"))
        and not (paper.parent / link.split("#")[0]).exists()
    ]
    if missing:
        raise ValueError(f"missing manuscript links: {missing}")
    aggregate = root / "analysis/recorded_noise_classifier_family_shared_bootstrap.json"
    result = json.loads(aggregate.read_text(encoding="utf-8"))
    all_sources = result["source_summaries"][-1]
    if all_sources["source"] != "all" or len(result["condition_results"]) != 15:
        raise ValueError("unexpected classifier grid")
    contrast = all_sources["interaction"]["dsp_minus_resnet"]["macro_auroc"]
    point = contrast["point"] * 100
    low, high = (v * 100 for v in contrast["ci95"])
    if not all(f"{v:+.3f}".replace("-", "−") in text for v in (point, low, high)):
        raise ValueError("classifier summary differs from manuscript")
    reconciliation = json.loads(
        (root / "analysis/recorded_noise_classifier_family_reconciliation.json").read_text(
            encoding="utf-8"
        )
    )
    normalized = aggregate.read_text(encoding="utf-8").encode("utf-8")
    if hashlib.sha256(normalized).hexdigest() != reconciliation["current_sha256"]:
        raise ValueError("classifier aggregate hash differs from reconciliation")
    if reconciliation["comparison_count"] != 90 or reconciliation["max_absolute_error_pp"] > 1e-7:
        raise ValueError("classifier point reconciliation failed")
    print(f"Manuscript links: {len(links)} checked; "
          "classifier grid and 90 reconciled estimates agree.")


if __name__ == "__main__":
    main()
