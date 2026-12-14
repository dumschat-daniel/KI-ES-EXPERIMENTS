# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy", "opencv-python-headless", "pyyaml", "pydantic", "ultralytics"]
# ///
"""Step 08: interactive HTML viewer comparing box variants (and model predictions) on validation images.

Picks N diverse val images (many classes, variants disagree), renders boxes client-side from embedded JSON.
Output: out/viewer.html, out/img/*.jpg, out/mask/*.png. Predictions run on CPU (GPU stays free for sweeps).
Usage: uv run build_viewer.py [--n 16]
"""
from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import CLASS_COLORS, IGNORE, OBJECT_CLASSES, YOLO_ID, image_for, load_mask, mask_paths  # noqa: E402
from config import EXP_ROOT, load_config  # noqa: E402
from labels import boxes_for  # noqa: E402

log = logging.getLogger("viewer")
OUT = Path(__file__).resolve().parent / "out"
SWEEP = EXP_ROOT / "configs" / "sweep"
# (label, variant yaml or None for default, short explanation)
VARIANTS = [
    ("Default", None, "Closing 3×3, 8er, min_area 100, min_side 4 (gewählt)"),
    ("Füllgrad-Filter", SWEEP / "low_fill_on.yaml", "große, dünn gefüllte Hindernis-Boxen entfernt (im Rauschen)"),
    ("min_area 25", EXP_ROOT / "configs/sweep_a4/min_area_25.yaml", "mehr kleine Boxen (im Rauschen)"),
    ("kein Closing", SWEEP / "close1.yaml", "mehr Fragmente (schlechter)"),
    ("Closing 5×5", SWEEP / "close5.yaml", "mehr Verschmelzung (schlechter)"),
    ("Watershed-Split", EXP_ROOT / "configs/sweep_a4/split_all_r5.yaml", "Blobs an Engstellen getrennt (deutlich schlechter)"),
]
PRED_RUNS = [("Vorhersage YOLO11n", "c_base"), ("Vorhersage YOLO11s", "c_yolo11s"), ("Vorhersage YOLO26s", "c_yolo26s")]


def pick_images(cfgs: list, n: int) -> list[Path]:
    scored = []
    for mp in mask_paths("validation"):
        m = load_mask(mp)
        present = [c for c in OBJECT_CLASSES if (m == c).any()]
        if len(present) < 2:
            continue
        counts = [len(boxes_for(m, list(OBJECT_CLASSES), c.labels)) for c in cfgs]
        spread = (max(counts) - min(counts)) / max(1, counts[0])
        if counts[0] < 6:
            continue
        scored.append((len(present) + min(spread, 1.0) + min(counts[0], 40) / 10, mp))
    scored.sort(key=lambda t: -t[0])
    # take every k-th of the top 3n for diversity instead of only the most extreme
    top = [mp for _, mp in scored[: 3 * n]]
    return top[:: 3][:n] if len(top) >= 3 * n else top[:n]


def mask_overlay(m: np.ndarray) -> np.ndarray:
    rgba = np.zeros((*m.shape, 4), np.uint8)
    for c, bgr in CLASS_COLORS.items():
        rgba[m == c] = (*bgr, 150)
    rgba[m == IGNORE] = (128, 128, 128, 110)
    return rgba  # BGRA for cv2.imwrite


def predictions(paths: list[Path]) -> list[tuple[str, dict[str, list]]]:
    from ultralytics import YOLO

    out, seen = [], set()
    for label, run in PRED_RUNS:
        w = EXP_ROOT / "runs" / run / "train" / "weights" / "best.pt"
        if not w.exists() or label in seen:
            continue
        seen.add(label)
        model = YOLO(str(w))
        per = {}
        for p in paths:
            r = model.predict(str(image_for(p)), imgsz=1152, conf=0.25, device="cpu", verbose=False)[0]
            per[p.stem] = [[int(c), *map(int, xyxy), round(float(s), 2)]
                           for c, xyxy, s in zip(r.boxes.cls.tolist(), r.boxes.xyxy.tolist(), r.boxes.conf.tolist())]
        out.append((f"{label} ({run})", per))
        log.info("predictions %s done", run)
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=16)
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", datefmt="%H:%M:%S")
    cfgs = [load_config(v) for _, v, _ in VARIANTS]
    paths = pick_images(cfgs, args.n)
    log.info("picked %d images", len(paths))
    (OUT / "img").mkdir(parents=True, exist_ok=True)
    (OUT / "mask").mkdir(parents=True, exist_ok=True)
    yolo_to_mask = {v: k for k, v in YOLO_ID.items()}
    images = []
    for p in paths:
        m = load_mask(p)
        cv2.imwrite(str(OUT / "img" / f"{p.stem}.jpg"), cv2.imread(str(image_for(p))), [cv2.IMWRITE_JPEG_QUALITY, 85])
        cv2.imwrite(str(OUT / "mask" / f"{p.stem}.png"), mask_overlay(m))
        boxes = [[[b.cls, b.x, b.y, b.x + b.w, b.y + b.h] for b in boxes_for(m, list(OBJECT_CLASSES), c.labels)]
                 for c in cfgs]
        images.append({"id": p.stem, "w": m.shape[1], "h": m.shape[0], "boxes": boxes})
    variants = [{"name": n, "desc": d, "pred": False} for n, _, d in VARIANTS]
    for name, per in predictions(paths):
        variants.append({"name": name, "desc": "Modell-Vorhersage, conf ≥ 0,25", "pred": True})
        for im in images:
            im["boxes"].append([[yolo_to_mask[c], x1, y1, x2, y2, s] for c, x1, y1, x2, y2, s in per[im["id"]]])
    data = {
        "classes": {str(k): v for k, v in OBJECT_CLASSES.items()},
        "colors": {str(k): "#%02x%02x%02x" % bgr[::-1] for k, bgr in CLASS_COLORS.items()},
        "variants": variants,
        "images": images,
    }
    html = (Path(__file__).resolve().parent / "template.html").read_text(encoding="utf-8")
    (OUT / "viewer.html").write_text(html.replace("/*DATA*/null", json.dumps(data)), encoding="utf-8")
    log.info("wrote %s", OUT / "viewer.html")


if __name__ == "__main__":
    main()
