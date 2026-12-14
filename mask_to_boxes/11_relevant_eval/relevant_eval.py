# /// script
# requires-python = ">=3.11,<3.14"
# dependencies = ["numpy", "opencv-python-headless", "pyyaml", "pydantic>=2", "ultralytics>=8.3", "torch", "torchvision", "torchmetrics", "pycocotools"]
#
# [[tool.uv.index]]
# name = "pytorch-cu128"
# url = "https://download.pytorch.org/whl/cu128"
# explicit = true
#
# [tool.uv.sources]
# torch = { index = "pytorch-cu128" }
# torchvision = { index = "pytorch-cu128" }
# ///
"""Step 11: evaluate on *relevant* objects only, per deployment resolution (existing weights, no training).

GT that fails the filter is marked iscrowd (predictions on it are neither TP nor FP); predictions failing the
same filter are dropped (symmetric, like COCO area ranges). Predictions with >= 50 % ignore (255) are dropped (step 10).
Filters (box in original 1152x768 pixels, s = imgsz / 1152):
  all      every object
  visible  min side * s >= 8 px  (object at least 8 px at the deployment resolution)
  near     box bottom in the lower half and height >= 10 % of the image (close to the walker)
Output: out/relevant_eval.md. Usage: uv run relevant_eval.py
"""
from __future__ import annotations

import logging
import sys
from collections.abc import Callable
from pathlib import Path

import numpy as np
import torch
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import IGNORE, OBJECT_CLASSES, image_for, load_mask, mask_paths  # noqa: E402
from config import EXP_ROOT  # noqa: E402

log = logging.getLogger("relevant_eval")
HERE = Path(__file__).resolve().parent
RUNS = ["e_11n_img320", "e_26n_img320", "e_11n_img416", "e_26n_img416", "e_11n_img512", "e_26n_img512",
        "b_img640", "e_26n_img640", "f_26n_img640_100ep", "f_26s_img640", "b_base", "b_yolo26n", "d_26n_img1536", "c_yolo26s"]
NAMES = list(OBJECT_CLASSES.values())
W, H = 1152, 768


def filters(imgsz: int) -> dict[str, Callable[[np.ndarray], np.ndarray]]:
    s = imgsz / W
    return {
        "all": lambda b: np.ones(len(b), bool),
        "visible": lambda b: np.minimum(b[:, 2] - b[:, 0], b[:, 3] - b[:, 1]) * s >= 8,
        "near": lambda b: (b[:, 3] >= H / 2) & ((b[:, 3] - b[:, 1]) >= 0.1 * H),
    }


def gt_boxes(label_file: Path) -> tuple[np.ndarray, np.ndarray]:
    a = np.array([list(map(float, l.split())) for l in label_file.read_text().splitlines() if l.strip()]).reshape(-1, 5)
    xy, wh = a[:, 1:3] * [W, H], a[:, 3:5] * [W, H]
    return np.concatenate([xy - wh / 2, xy + wh / 2], 1), a[:, 0].astype(int)


def ignore_frac(ii: np.ndarray, b: np.ndarray) -> np.ndarray:
    x1, y1, x2, y2 = (np.clip(b.round().astype(int), 0, [W - 1, H - 1, W - 1, H - 1])).T
    area = np.maximum(1, (x2 - x1) * (y2 - y1))
    return (ii[y2, x2] - ii[y1, x2] - ii[y2, x1] + ii[y1, x1]) / area


def main() -> None:
    from torchmetrics.detection import MeanAveragePrecision
    from ultralytics import YOLO

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", datefmt="%H:%M:%S")
    masks = mask_paths("validation")
    gts, iis = [], []
    for mp in masks:
        gts.append(gt_boxes(mp.parent.parent / "labels" / f"{mp.stem}.txt"))
        m = load_mask(mp)
        ii = np.zeros((H + 1, W + 1)); ii[1:, 1:] = (m == IGNORE).cumsum(0).cumsum(1)
        iis.append(ii)
    lines = ["# Step 11 - Relevant-object evaluation (validation)", "",
             "mAP50-95 / mAP50 (torchmetrics COCO). Ignore-aware (step 10) in all columns. n_gt = relevant GT boxes.", "",
             "| Run | Modell | imgsz | Filter | n_gt | mAP50-95 | mAP50 | " + " | ".join(NAMES) + " |",
             "|---|---|---|---|---|---|---|" + "---|" * len(NAMES)]
    for run in RUNS:
        rd = EXP_ROOT / "runs" / run
        w = rd / "train" / "weights" / "best.pt"
        if not w.exists():
            log.warning("skip %s", run); continue
        ev = yaml.safe_load((rd / "run.yaml").read_text(encoding="utf-8"))["config"]["eval"]
        imgsz = ev["imgsz"]
        model = YOLO(str(w))
        preds = []
        for mp in masks:
            r = model.predict(str(image_for(mp)), imgsz=imgsz, conf=0.001, max_det=300, device=0, verbose=False)[0]
            preds.append((r.boxes.xyxy.cpu().numpy(), r.boxes.conf.cpu().numpy(), r.boxes.cls.cpu().numpy().astype(int)))
        for fname, f in filters(imgsz).items():
            metric = MeanAveragePrecision(iou_type="bbox", class_metrics=True)
            n_gt = 0
            for (pb, pc, pl), (gb, gl), ii in zip(preds, gts, iis):
                keep = (ignore_frac(ii, pb) < 0.5) & f(pb) if len(pb) else np.zeros(0, bool)
                rel = f(gb) if len(gb) else np.zeros(0, bool)
                n_gt += int(rel.sum())
                metric.update(
                    [{"boxes": torch.from_numpy(pb[keep]).float(), "scores": torch.from_numpy(pc[keep]).float(),
                      "labels": torch.from_numpy(pl[keep]).long()}],
                    [{"boxes": torch.from_numpy(gb).float().reshape(-1, 4), "labels": torch.from_numpy(gl).long(),
                      "iscrowd": torch.from_numpy(~rel).long()}])
            res = metric.compute()
            per = dict(zip(res["classes"].tolist(), res["map_per_class"].tolist()))
            lines.append(f"| {run} | {ev['model'].removesuffix('.pt')} | {imgsz} | {fname} | {n_gt} | {res['map']:.4f} | "
                         f"{res['map_50']:.4f} | " + " | ".join(f"{max(per.get(i, -1), -1):.4f}" for i in range(len(NAMES))) + " |")
            log.info(lines[-1])
    (HERE / "out").mkdir(exist_ok=True)
    (HERE / "out" / "relevant_eval.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
