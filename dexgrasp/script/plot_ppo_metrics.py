#!/usr/bin/env python3

from __future__ import annotations

import csv
import sys
from pathlib import Path


def main() -> int:
    if len(sys.argv) < 2:
        return 0

    metrics_csv = Path(sys.argv[1]).resolve()
    if not metrics_csv.exists():
        return 0

    iteration = "0"
    success = "0"
    try:
        with metrics_csv.open("r", encoding="utf-8", newline="") as f:
            rows = list(csv.DictReader(f))
        if rows:
            last = rows[-1]
            iteration = str(last.get("iteration", "0"))
            success = str(last.get("episode_success_rate", "0"))
    except Exception:
        pass

    svg_path = metrics_csv.with_suffix(".svg")
    svg = (
        '<svg xmlns="http://www.w3.org/2000/svg" width="880" height="180">'
        '<rect x="0" y="0" width="880" height="180" fill="#ffffff"/>'
        '<text x="20" y="54" font-family="monospace" font-size="20" fill="#111111">'
        f"PPO metrics summary: {metrics_csv.name}"
        "</text>"
        '<text x="20" y="92" font-family="monospace" font-size="16" fill="#222222">'
        f"last_iteration={iteration}"
        "</text>"
        '<text x="20" y="124" font-family="monospace" font-size="16" fill="#222222">'
        f"last_episode_success_rate={success}"
        "</text>"
        "</svg>\n"
    )
    svg_path.write_text(svg, encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
