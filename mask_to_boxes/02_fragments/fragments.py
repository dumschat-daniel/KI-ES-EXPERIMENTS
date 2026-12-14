# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy", "opencv-python-headless", "pyyaml"]
# ///
"""Step 02: how many tiny components are fragments of larger objects, and what closing does about it."""
from __future__ import annotations

import random
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import CLASS_COLORS, OBJECT_CLASSES, components, image_for, load_mask, mask_paths, pmap  # noqa: E402

OUT = Path(__file__).parent / "out"
KERNELS = (1, 3, 5, 7)
SMALL = 50  # px


def analyze(mp: Path) -> dict[int, dict]:
    m = load_mask(mp)
    res = {}
    for c in OBJECT_CLASSES:
        b = (m == c).astype(np.uint8)
        if not b.any():
            continue
        n, lab, st, _ = cv2.connectedComponentsWithStats(b, connectivity=8)
        small = [i for i in range(1, n) if st[i, 4] < SMALL]
        big = np.isin(lab, [i for i in range(1, n) if st[i, 4] >= SMALL]).astype(np.uint8)
        near = cv2.dilate(big, np.ones((11, 11), np.uint8))  # within ~5 px of a larger same-class blob
        res[c] = {
            "small": len(small),
            "small_near_big": sum(bool(near[lab == i].any()) for i in small),
            "n_by_kernel": {k: len(components(m, c, k)) for k in KERNELS},
        }
    return res


def overlay(mp: Path, kernel: int) -> np.ndarray:
    m = load_mask(mp)
    img = cv2.imread(str(image_for(mp)))
    for c, col in CLASS_COLORS.items():
        for k in components(m, c, kernel):
            cv2.rectangle(img, (k.x, k.y), (k.x + k.w, k.y + k.h), col, 1 if k.area < SMALL else 2)
    cv2.putText(img, f"close={kernel}", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)
    return img


def main() -> None:
    OUT.mkdir(exist_ok=True)
    paths = mask_paths("training")
    res = pmap(analyze, paths)

    lines = [
        "# Step 02 - Fragments & closing (training split)",
        "",
        f"Small = component area < {SMALL} px. 'near big' = within ~5 px of a >= {SMALL} px blob of the same class.",
        "",
        "| class | small | small near big | " + " | ".join(f"comps close={k}" for k in KERNELS) + " |",
        "|---|---|---|" + "---|" * len(KERNELS),
    ]
    for c, name in OBJECT_CLASSES.items():
        rs = [r[c] for r in res if c in r]
        small = sum(r["small"] for r in rs)
        near = sum(r["small_near_big"] for r in rs)
        counts = [sum(r["n_by_kernel"][k] for r in rs) for k in KERNELS]
        lines.append(f"| {name} | {small} | {near} ({near / max(small, 1):.0%}) | " + " | ".join(map(str, counts)) + " |")
    report = "\n".join(lines)
    (OUT / "fragments.md").write_text(report, encoding="utf-8")
    print(report)

    # visual comparison raw vs. close=5 on random images + the most fragmented one
    random.seed(0)
    worst = max(range(len(res)), key=lambda i: sum(r["small"] for r in res[i].values()))
    for mp in [paths[worst], *random.sample(paths, 4)]:
        img = np.hstack([overlay(mp, 1), overlay(mp, 5)])
        cv2.imwrite(str(OUT / f"close_compare_{mp.stem}.jpg"), cv2.resize(img, None, fx=0.6, fy=0.6))


if __name__ == "__main__":
    main()
