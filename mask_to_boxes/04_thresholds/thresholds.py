# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy", "opencv-python-headless", "pyyaml"]
# ///
"""Step 04: effect of the minimum-area filter (after closing) on box count, pixel coverage and box size."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import CLOSE_KERNEL, MIN_SIDE, OBJECT_CLASSES, components, load_mask, mask_paths, pmap  # noqa: E402

OUT = Path(__file__).parent / "out"
MIN_AREAS = (0, 25, 50, 100, 200, 400)
TRAIN_W = (1152, 640)  # native width and a typical YOLO imgsz


def analyze(mp: Path) -> np.ndarray:
    m = load_mask(mp)
    rows = [(k.cls, k.area, min(k.w, k.h)) for c in OBJECT_CLASSES for k in components(m, c, CLOSE_KERNEL)]
    return np.array(rows, dtype=np.int64).reshape(-1, 3)


def main() -> None:
    OUT.mkdir(exist_ok=True)
    allc = np.concatenate(pmap(analyze, mask_paths("training")))
    lines = [
        f"# Step 04 - Min-area threshold (training, close={CLOSE_KERNEL}, min_side={MIN_SIDE})",
        "",
        "Cell = boxes kept / share of class pixels covered by kept boxes.",
        "",
        "| class | " + " | ".join(f"area>={a}" for a in MIN_AREAS) + " |",
        "|---|" + "---|" * len(MIN_AREAS),
    ]
    for c, name in OBJECT_CLASSES.items():
        x = allc[allc[:, 0] == c]
        cells = []
        for a in MIN_AREAS:
            keep = (x[:, 1] >= a) & (x[:, 2] >= MIN_SIDE)
            cells.append(f"{keep.sum()} / {x[keep, 1].sum() / x[:, 1].sum():.1%}")
        lines.append(f"| {name} | " + " | ".join(cells) + " |")

    lines += ["", "Shorter box side of kept boxes (area >= 100), percentiles p10 / p50:", "",
              "| class | " + " | ".join(f"@{w}px width" for w in TRAIN_W) + " |", "|---|" + "---|" * len(TRAIN_W)]
    for c, name in OBJECT_CLASSES.items():
        x = allc[(allc[:, 0] == c) & (allc[:, 1] >= 100) & (allc[:, 2] >= MIN_SIDE)]
        s = x[:, 2].astype(float)
        cells = [f"{np.percentile(s * w / 1152, 10):.1f} / {np.percentile(s * w / 1152, 50):.1f}" for w in TRAIN_W]
        lines.append(f"| {name} | " + " | ".join(cells) + " |")
    report = "\n".join(lines)
    (OUT / "thresholds.md").write_text(report, encoding="utf-8")
    print(report)


if __name__ == "__main__":
    main()
