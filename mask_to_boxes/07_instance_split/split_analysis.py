# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy", "opencv-python-headless", "pyyaml"]
# ///
"""Step 07: split fused same-class blobs with a distance-transform watershed.

Markers = connected regions where the distance to the blob border exceeds r (= erosion by a disk of radius r).
A blob with >= 2 markers is split by watershed; blobs with 0/1 markers stay whole (thin poles are never lost).
Outputs: out/split.md (how often splitting triggers per class and r), out/split_<class>.jpg (before/after).
"""
from __future__ import annotations

import random
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import CLASS_COLORS, OBJECT_CLASSES, image_for, load_mask, mask_paths, pmap  # noqa: E402

OUT = Path(__file__).parent / "out"
RADII = (3, 5, 8, 12)
MIN_MARKER = 30  # px; smaller markers are noise
CLOSE = 3


def split_regions(binary: np.ndarray, r: float, min_marker: int = MIN_MARKER) -> np.ndarray:
    """Return an int32 label image (0 = background) with fused blobs split by watershed."""
    n_cc, cc = cv2.connectedComponents(binary, connectivity=8)
    dist = cv2.distanceTransform(binary, cv2.DIST_L2, 5)
    n_m, mk = cv2.connectedComponents((dist > r).astype(np.uint8), connectivity=8)
    markers = np.zeros(binary.shape, np.int32)
    markers[binary == 0] = 1  # background marker
    nxt = 2
    sizes = np.bincount(mk.ravel(), minlength=n_m)
    has_marker = np.zeros(n_cc, bool)
    for m in range(1, n_m):
        if sizes[m] >= min_marker:
            sel = mk == m
            markers[sel] = nxt
            has_marker[cc[sel][0]] = True
            nxt += 1
    for c in np.flatnonzero(~has_marker[1:]) + 1:  # blobs without a marker stay whole
        markers[cc == c] = nxt
        nxt += 1
    relief = cv2.cvtColor(255 - cv2.normalize(dist, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8), cv2.COLOR_GRAY2BGR)
    ws = cv2.watershed(relief, markers)
    ws[(ws <= 1) | (binary == 0)] = 0  # drop background and watershed ridges (-1)
    return ws


def boxes(labels: np.ndarray) -> list[tuple[int, int, int, int, int]]:
    out = []
    for lab in np.unique(labels[labels > 0]):
        ys, xs = np.nonzero(labels == lab)
        out.append((xs.min(), ys.min(), xs.max() - xs.min() + 1, ys.max() - ys.min() + 1, len(xs)))
    return out


def prep(m: np.ndarray, c: int) -> np.ndarray:
    b = (m == c).astype(np.uint8)
    return cv2.morphologyEx(b, cv2.MORPH_CLOSE, np.ones((CLOSE, CLOSE), np.uint8))


def analyze(mp: Path) -> dict[tuple[int, float], tuple[int, int]]:
    m = load_mask(mp)
    res = {}
    for c in OBJECT_CLASSES:
        b = prep(m, c)
        if not b.any():
            continue
        st = cv2.connectedComponentsWithStats(b, connectivity=8)[2][1:]
        n_before = int((st[:, 4] >= 100).sum())
        for r in RADII:
            n_after = sum(a >= 100 for *_, a in boxes(split_regions(b, r)))
            res[(c, r)] = (n_before, n_after)
    return res


def draw(img: np.ndarray, bxs: list, col: tuple[int, int, int]) -> np.ndarray:
    img = img.copy()
    for x, y, w, h, a in bxs:
        if a >= 100:
            cv2.rectangle(img, (int(x), int(y)), (int(x + w), int(y + h)), col, 2)
    return img


def main() -> None:
    OUT.mkdir(exist_ok=True)
    paths = mask_paths("training")
    random.seed(0)
    subset = random.sample(paths, 400)  # watershed per class+radius is slow; 400 images are enough for rates
    res = pmap(analyze, subset)
    lines = ["# Step 07 - Instance splitting (distance-transform watershed)", "",
             f"400 random training images, close={CLOSE}, min_marker={MIN_MARKER} px, boxes >= 100 px counted.", "",
             "| class | boxes before | " + " | ".join(f"r={r}" for r in RADII) + " |", "|---|---|" + "---|" * len(RADII)]
    for c, name in OBJECT_CLASSES.items():
        before = sum(x[(c, RADII[0])][0] for x in res if (c, RADII[0]) in x)
        cells = []
        for r in RADII:
            after = sum(x[(c, r)][1] for x in res if (c, r) in x)
            cells.append(f"{after} ({(after - before) / max(before, 1):+.0%})")
        lines.append(f"| {name} | {before} | " + " | ".join(cells) + " |")
    report = "\n".join(lines)
    (OUT / "split.md").write_text(report, encoding="utf-8")
    print(report)

    # visuals: images where splitting changes the most, per class, r=5 and r=8
    for c, name in OBJECT_CLASSES.items():
        ranked = sorted(zip(subset, res), key=lambda t: -(t[1].get((c, 5), (0, 0))[1] - t[1].get((c, 5), (0, 0))[0]))
        tiles = []
        for mp, _ in ranked[:3]:
            m, img = load_mask(mp), cv2.imread(str(image_for(mp)))
            b = prep(m, c)
            before = boxes(cv2.connectedComponents(b, connectivity=8)[1])
            row = [draw(img, before, (0, 0, 255))] + [draw(img, boxes(split_regions(b, r)), CLASS_COLORS[c]) for r in (5, 8)]
            for t, lbl in zip(row, ("no split", "r=5", "r=8"), strict=True):
                cv2.putText(t, f"{name} {lbl}", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)
            tiles.append(np.hstack(row))
        cv2.imwrite(str(OUT / f"split_{name}.jpg"), cv2.resize(np.vstack(tiles), None, fx=0.4, fy=0.4))


if __name__ == "__main__":
    main()
