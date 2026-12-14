# /// script
# requires-python = ">=3.11,<3.14"
# dependencies = ["numpy", "opencv-python-headless", "pyyaml", "pydantic>=2", "ultralytics>=8.3", "torch", "torchvision"]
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
"""Step 12: crop at inference only vs. crop at training too.

Evaluates full-image models (phase E) on the cropped validation set of the matching f_*_crop run
(same crop, same labels), so crop-trained and full-trained models are compared on identical GT.
Output: out/crop_eval.md. Usage: uv run crop_eval.py (after the f_*_crop runs)
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from config import EXP_ROOT  # noqa: E402

HERE = Path(__file__).resolve().parent
# (crop run providing the cropped val set + its own crop-trained result, full-image model to compare)
PAIRS = [("f_26n_img320_crop", "e_26n_img320"), ("f_26n_img416_crop", "e_26n_img416")]


def main() -> None:
    from ultralytics import YOLO

    (HERE / "out").mkdir(exist_ok=True)
    os.chdir(HERE / "out")
    lines = ["# Step 12 - Crop: inference-only vs. training+inference (cropped validation set)", "",
             "| Crop-Datensatz | Modell | trainiert auf | imgsz | mAP50-95 | mAP50 | person | vehicle | bicycle | traffic_light | obstacle |",
             "|---|---|---|---|---|---|---|---|---|---|---|"]
    for crop_run, full_run in PAIRS:
        data = EXP_ROOT / "runs" / crop_run / "data" / "data.yaml"
        if not data.exists():
            continue
        for run, trained in ((full_run, "Vollbild"), (crop_run, "Crop")):
            imgsz = yaml.safe_load((EXP_ROOT / "runs" / run / "run.yaml").read_text(encoding="utf-8"))["config"]["eval"]["imgsz"]
            m = YOLO(str(EXP_ROOT / "runs" / run / "train" / "weights" / "best.pt")).val(
                data=str(data), imgsz=imgsz, batch=8, device=0, plots=False, verbose=False,
                project=str(HERE / "out" / "ul"), name=f"{run}_on_{crop_run}", exist_ok=True)
            per = [f"{m.box.maps[i]:.4f}" for i in range(5)]
            lines.append(f"| {crop_run} | {run} | {trained} | {imgsz} | {m.box.map:.4f} | {m.box.map50:.4f} | " + " | ".join(per) + " |")
    (HERE / "out" / "crop_eval.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
