# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy", "opencv-python-headless", "pyyaml"]
# ///
"""Step 01c: visualize interior 255 regions (white) next to objects (colored)."""
from __future__ import annotations

import random
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import CLASS_COLORS, IGNORE, image_for, load_mask, mask_paths  # noqa: E402

OUT = Path(__file__).parent / "out"
random.seed(1)
rows = []
for mp in random.sample(mask_paths("training"), 40):
    m = load_mask(mp)
    ign = (m == IGNORE).astype(np.uint8)
    n, lab = cv2.connectedComponents(ign, connectivity=8)
    border = set(np.unique(np.concatenate([lab[0], lab[-1], lab[:, 0], lab[:, -1]]))) - {0}
    interior = (ign > 0) & ~np.isin(lab, list(border))
    if interior.sum() < 2000:
        continue
    img = cv2.imread(str(image_for(mp)))
    over = img.copy()
    for c, col in CLASS_COLORS.items():
        over[m == c] = col
    over[interior] = (255, 255, 255)
    over[np.isin(lab, list(border))] = (128, 128, 128)
    rows.append(np.hstack([img, cv2.addWeighted(img, 0.3, over, 0.7, 0)]))
    if len(rows) == 3:
        break
cv2.imwrite(str(OUT / "ignore_interior.jpg"), cv2.resize(np.vstack(rows), None, fx=0.45, fy=0.45))
