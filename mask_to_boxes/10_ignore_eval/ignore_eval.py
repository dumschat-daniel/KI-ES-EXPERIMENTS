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
"""Step 10: how much mAP do correct detections on ignore (255) regions cost?

Some objects (e.g. people) are labelled 255 in the masks, so they have no GT box; a model that detects them gets FPs.
Ignore-aware eval: drop predictions whose box contains >= t of 255 pixels (t = 1.0 = no filter), then COCO mAP
(torchmetrics). Same metric for both, so only the delta matters (absolute values differ slightly from ultralytics).
Output: out/ignore_eval.md. Usage: uv run ignore_eval.py
"""
from __future__ import annotations

import logging
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import IGNORE, OBJECT_CLASSES, image_for, load_mask, mask_paths  # noqa: E402
from config import EXP_ROOT  # noqa: E402

log = logging.getLogger("ignore_eval")
HERE = Path(__file__).resolve().parent
RUNS = ["c_base", "c_yolo26n", "c_yolo26s"]
SPLITS = ["validation", "testing"]
THRESH = [1.0, 0.5, 0.3]  # 1.0 = no filtering
NAMES = list(OBJECT_CLASSES.values())


def gt_boxes(label_file: Path, w: int, h: int) -> dict[str, torch.Tensor]:
    rows = [list(map(float, l.split())) for l in label_file.read_text().splitlines() if l.strip()]
    a = torch.tensor(rows).reshape(-1, 5)
    xy = a[:, 1:3] * torch.tensor([w, h]); wh = a[:, 3:5] * torch.tensor([w, h])
    return {"boxes": torch.cat([xy - wh / 2, xy + wh / 2], 1), "labels": a[:, 0].long()}


def ignore_frac(ign_int: np.ndarray, b: np.ndarray) -> float:
    x1, y1, x2, y2 = np.clip(b.round().astype(int), 0, [ign_int.shape[1] - 1, ign_int.shape[0] - 1] * 2)
    area = max(1, (x2 - x1) * (y2 - y1))
    return float(ign_int[y2, x2] - ign_int[y1, x2] - ign_int[y2, x1] + ign_int[y1, x1]) / area


def main() -> None:
    from torchmetrics.detection import MeanAveragePrecision
    from ultralytics import YOLO

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", datefmt="%H:%M:%S")
    lines = ["# Step 10 - Ignore-aware evaluation", "",
             "Predictions dropped if >= t of their box area is 255. t = 1.0: no filter. mAP = COCO mAP50-95 (torchmetrics).", "",
             "| Run | Split | t | dropped preds (conf>=0.25) | mAP50-95 | mAP50 | " + " | ".join(NAMES) + " |",
             "|---|---|---|---|---|---|" + "---|" * len(NAMES)]
    for run in RUNS:
        model = YOLO(str(EXP_ROOT / "runs" / run / "train" / "weights" / "best.pt"))
        for split in SPLITS:
            preds, gts, ign = [], [], []
            for mp in mask_paths(split):
                m = load_mask(mp)
                h, w = m.shape
                r = model.predict(str(image_for(mp)), imgsz=1152, conf=0.001, max_det=300, device=0, verbose=False)[0]
                preds.append((r.boxes.xyxy.cpu().numpy(), r.boxes.conf.cpu().numpy(), r.boxes.cls.cpu().numpy().astype(int)))
                gts.append(gt_boxes(mp.parent.parent / "labels" / f"{mp.stem}.txt", w, h))
                ii = np.zeros((h + 1, w + 1), np.float64); ii[1:, 1:] = (m == IGNORE).cumsum(0).cumsum(1)
                ign.append(ii)
            for t in THRESH:
                metric = MeanAveragePrecision(iou_type="bbox", class_metrics=True)
                dropped = 0
                for (xyxy, conf, cls), gt, ii in zip(preds, gts, ign):
                    keep = np.array([ignore_frac(ii, b) < t for b in xyxy], bool) if t < 1.0 else np.ones(len(xyxy), bool)
                    dropped += int((~keep & (conf >= 0.25)).sum())
                    metric.update([{"boxes": torch.from_numpy(xyxy[keep]).float(), "scores": torch.from_numpy(conf[keep]).float(),
                                    "labels": torch.from_numpy(cls[keep]).long()}], [gt])
                res = metric.compute()
                per = dict(zip(res["classes"].tolist(), res["map_per_class"].tolist()))
                lines.append(f"| {run} | {split} | {t} | {dropped} | {res['map']:.4f} | {res['map_50']:.4f} | "
                             + " | ".join(f"{per.get(i, float('nan')):.4f}" for i in range(len(NAMES))) + " |")
                log.info(lines[-1])
    (HERE / "out").mkdir(exist_ok=True)
    (HERE / "out" / "ignore_eval.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
