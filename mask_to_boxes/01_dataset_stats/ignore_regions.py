# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy", "opencv-python-headless", "pyyaml"]
# ///
"""Step 01b: what does 255 mark? Padding (255 region touching the image border) vs. interior ignore regions,
and how many object components touch each."""
from __future__ import annotations

import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import CLOSE_KERNEL, IGNORE, OBJECT_CLASSES, components, load_mask, mask_paths, pmap  # noqa: E402

OUT = Path(__file__).parent / "out"


def analyze(mp: Path) -> dict:
    m = load_mask(mp)
    ign = (m == IGNORE).astype(np.uint8)
    n, lab = cv2.connectedComponents(ign, connectivity=8)
    border_ids = set(np.unique(np.concatenate([lab[0], lab[-1], lab[:, 0], lab[:, -1]]))) - {0}
    pad = np.isin(lab, list(border_ids))
    interior = (ign > 0) & ~pad
    near_pad = cv2.dilate(pad.astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool)
    near_int = cv2.dilate(interior.astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool)
    res = {"pad_px": int(pad.sum()), "interior_px": int(interior.sum())}
    for c in OBJECT_CLASSES:
        b = cv2.morphologyEx((m == c).astype(np.uint8), cv2.MORPH_CLOSE, np.ones((CLOSE_KERNEL,) * 2, np.uint8))
        nc, cl, st, _ = cv2.connectedComponentsWithStats(b, connectivity=8)
        keep = [i for i in range(1, nc) if st[i, 4] >= 100]
        tp = set(np.unique(cl[near_pad]).tolist())
        ti = set(np.unique(cl[near_int]).tolist())
        res[c] = (len(keep), sum(i in tp for i in keep), sum(i in ti for i in keep))
    return res


def main() -> None:
    res = pmap(analyze, mask_paths("training"))
    tot = sum(r["pad_px"] + r["interior_px"] for r in res)
    lines = ["", "## What 255 marks (training)", "",
             f"- padding (255 connected to image border, incl. ignore regions reaching the border): {sum(r['pad_px'] for r in res) / tot:.0%} of 255 px",
             f"- interior ignore regions: {sum(r['interior_px'] for r in res) / tot:.0%} of 255 px", "",
             "| class | boxes (>=100 px) | touch border-255 | touch interior 255 |", "|---|---|---|---|"]
    for c, name in OBJECT_CLASSES.items():
        n, p, i = (sum(r[c][k] for r in res) for k in range(3))
        lines.append(f"| {name} | {n} | {p / n:.0%} | {i / n:.0%} |")
    report = "\n".join(lines)
    with (OUT / "stats.md").open("a", encoding="utf-8") as f:
        f.write(report + "\n")
    print(report)


if __name__ == "__main__":
    main()
