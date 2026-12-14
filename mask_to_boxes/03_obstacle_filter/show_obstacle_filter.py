# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy", "opencv-python-headless", "pyyaml"]
# ///
"""Step 03: montage of obstacle components that a fill/area filter would drop vs. borderline ones it would keep."""
from __future__ import annotations

import random
from pathlib import Path

import cv2
import numpy as np

import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import CLOSE_KERNEL, DATA_ROOT, components, image_for, load_mask  # noqa: E402

OUT = Path(__file__).parent / "out"
TILE = 220


def tile(mask_path: Path, c, label: str) -> np.ndarray:
    img = cv2.imread(str(image_for(mask_path)))
    m = load_mask(mask_path)
    over = img.copy()
    over[m == 8] = (0, 255, 255)
    img = cv2.addWeighted(img, 0.5, over, 0.5, 0)
    pad = 20
    x0, y0 = max(c.x - pad, 0), max(c.y - pad, 0)
    crop = img[y0 : c.y + c.h + pad, x0 : c.x + c.w + pad].copy()
    cv2.rectangle(crop, (c.x - x0, c.y - y0), (c.x - x0 + c.w, c.y - y0 + c.h), (0, 0, 255), 2)
    s = TILE / max(crop.shape[:2])
    crop = cv2.resize(crop, None, fx=s, fy=s)
    canvas = np.zeros((TILE + 18, TILE, 3), np.uint8)
    canvas[: crop.shape[0], : crop.shape[1]] = crop
    cv2.putText(canvas, label, (2, TILE + 13), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1)
    return canvas


def montage(tiles: list[np.ndarray], cols: int = 6) -> np.ndarray:
    tiles += [np.zeros_like(tiles[0])] * (-len(tiles) % cols)
    return np.vstack([np.hstack(tiles[i : i + cols]) for i in range(0, len(tiles), cols)])


def main() -> None:
    OUT.mkdir(exist_ok=True)
    dropped, borderline = [], []
    for mp in sorted((DATA_ROOT / "training" / "masks").glob("*.png")):
        for c in components(load_mask(mp), 8, CLOSE_KERNEL):
            if c.area > 5000 and c.fill < 0.15:
                dropped.append((mp, c))
            elif c.area > 5000 and c.fill < 0.30:
                borderline.append((mp, c))
    print(f"drop: {len(dropped)}  borderline kept (0.15<=fill<0.30): {len(borderline)}")
    random.seed(0)
    for name, items in (("obstacle_dropped", dropped), ("obstacle_borderline_kept", borderline)):
        sample = random.sample(items, min(24, len(items)))
        img = montage([tile(mp, c, f"fill={c.fill:.2f} a={c.area} {c.w}x{c.h}") for mp, c in sample])
        cv2.imwrite(str(OUT / f"{name}.jpg"), img)


if __name__ == "__main__":
    main()
