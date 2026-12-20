"""Check the concise submission draft against the archived study and venue limits."""

from __future__ import annotations

import json
import re
from pathlib import Path


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    path = root / "paper/submission.md"
    text = path.read_text(encoding="utf-8")
    if re.search(r"\[[A-Z_]+\]", text):
        raise ValueError("submission still contains template markers")
    body = text.split("## References", 1)[0]
    words = len(re.findall(r"\S+", body))
    figures = [int(n) for n in re.findall(r"\*Figure (\d+)\.", text)]
    images = re.findall(r"!\[[^\]]*\]\(([^)]+)\)", text)
    if words > 10000 or len(figures) > 12 or figures != list(range(1, len(images) + 1)):
        raise ValueError(f"venue limits or figure order differ: {words} words, {figures}")
    links = re.findall(r"!?\[[^\]]*\]\(([^)]+)\)", text)
    for link in links:
        if not link.startswith(("https://", "http://", "#")):
            if not (path.parent / link.split("#")[0]).exists():
                raise ValueError(f"missing submission link {link}")
    data = json.loads(
        (root / "analysis/recorded_noise_afe_amplifier_input_noise.json").read_text(
            encoding="utf-8"
        )
    )
    for row in data["summaries_by_level"][1:]:
        value = row["mean_auroc_change_vs_zero_noise_pp"]
        if f"{value:+.3f}".replace("-", "−") not in text:
            raise ValueError(f"amplifier result {value} missing from submission")
    print(f"Submission draft checked with {words} words and {len(figures)} figures.")


if __name__ == "__main__":
    main()
