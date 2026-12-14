# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy", "opencv-python-headless", "pyyaml"]
# ///
"""Step 02b: closing trade-off. Good merge = fragment (<200 px) absorbed; bad merge = two objects (>=200 px) fused."""
from __future__ import annotations

import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import OBJECT_CLASSES, load_mask, mask_paths, pmap  # noqa: E402

OUT = Path(__file__).parent / "out"
KERNELS = (3, 5, 7)
OBJ = 200  # px: raw components at least this large count as an object on their own


def analyze(mp: Path) -> dict[tuple[int, int], tuple[int, int]]:
    m = load_mask(mp)
    res = {}
    for c in OBJECT_CLASSES:
        b = (m == c).astype(np.uint8)
        if not b.any():
            continue
        n, lab, st, _ = cv2.connectedComponentsWithStats(b, connectivity=8)
        is_obj = st[:, 4] >= OBJ
        for k in KERNELS:
            closed = cv2.morphologyEx(b, cv2.MORPH_CLOSE, np.ones((k, k), np.uint8))
            clab = cv2.connectedComponents(closed, connectivity=8)[1]
            # map each raw component to its closed component (closing only grows, so any pixel works)
            flat_lab, flat_clab = lab.ravel(), clab.ravel()
            idx = np.flatnonzero(flat_lab)
            _, pos = np.unique(flat_lab[idx], return_index=True)
            raw_ids = flat_lab[idx[pos]]
            parent = flat_clab[idx[pos]]
            good = bad = 0
            for p in np.unique(parent):
                members = raw_ids[parent == p]
                if len(members) < 2:
                    continue
                n_obj = int(is_obj[members].sum())
                bad += max(n_obj - 1, 0)
                good += len(members) - max(n_obj, 1)
            res[(c, k)] = (good, bad)
    return res


def main() -> None:
    res = pmap(analyze, mask_paths("training"))
    lines = [
        "",
        "## Closing trade-off (training)",
        "",
        f"good = fragments merged into an object; bad = extra objects (>= {OBJ} px each) fused into one.",
        "",
        "| class | " + " | ".join(f"k={k} good / bad" for k in KERNELS) + " |",
        "|---|" + "---|" * len(KERNELS),
    ]
    for c, name in OBJECT_CLASSES.items():
        cells = []
        for k in KERNELS:
            g = sum(r.get((c, k), (0, 0))[0] for r in res)
            b = sum(r.get((c, k), (0, 0))[1] for r in res)
            cells.append(f"{g} / {b}")
        lines.append(f"| {name} | " + " | ".join(cells) + " |")
    report = "\n".join(lines)
    with (OUT / "fragments.md").open("a", encoding="utf-8") as f:
        f.write("\n" + report + "\n")
    print(report)


if __name__ == "__main__":
    main()
