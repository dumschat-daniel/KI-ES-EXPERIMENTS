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
"""Step 09: evaluate the trained phase-C weights once on the held-out testing split (no retraining).

Test GT = default labels in <dataset>/testing/labels (written by step 05). Same val settings as run.py.
Output: out/test.md (val vs test mAP per run). Usage: uv run test_eval.py
"""
from __future__ import annotations

import logging
import os
import sys
from pathlib import Path

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from config import EXP_ROOT  # noqa: E402

log = logging.getLogger("test_eval")
HERE = Path(__file__).resolve().parent
RUNS = ["c_base", "c_base_s1", "c_yolo26n", "c_yolo11s", "c_yolo26s", "c_close5"]
DATA = EXP_ROOT / "05_convert" / "out" / "sensation_det.yaml"


def main() -> None:
    from ultralytics import YOLO

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", datefmt="%H:%M:%S")
    (HERE / "out").mkdir(exist_ok=True)
    os.chdir(HERE / "out")  # ultralytics writes runs/ relative to cwd
    rows = []
    for name in RUNS:
        run_yaml = EXP_ROOT / "runs" / name / "run.yaml"
        weights = EXP_ROOT / "runs" / name / "train" / "weights" / "best.pt"
        if not weights.exists():
            log.warning("skip %s (no weights)", name)
            continue
        r = yaml.safe_load(run_yaml.read_text(encoding="utf-8"))
        ev = r["results"]["eval"]
        m = YOLO(str(weights)).val(data=str(DATA), split="test", imgsz=r["config"]["eval"]["imgsz"], batch=8,
                                   rect=r["config"]["eval"]["rect"], device=0, plots=False, verbose=False,
                                   project=str(HERE / "out" / "ul"), name=name, exist_ok=True)
        per = {m.names[c]: round(float(m.box.maps[c]), 4) for c in m.box.ap_class_index}
        rows.append((name, r["config"]["eval"]["model"], ev["map50_95"], round(float(m.box.map), 4),
                     round(float(m.box.map50), 4), per))
        log.info("%s test mAP50-95=%.4f (val %.4f)", name, m.box.map, ev["map50_95"])
    classes = list(rows[0][5]) if rows else []
    lines = ["# Step 09 - Test split (281 held-out images, evaluated once)", "",
             "| Run | Modell | val mAP50-95 | test mAP50-95 | test mAP50 | " + " | ".join(classes) + " |",
             "|---|---|---|---|---|" + "---|" * len(classes)]
    lines += [f"| {n} | {mdl} | {v} | {t} | {t50} | " + " | ".join(str(per[c]) for c in classes) + " |"
              for n, mdl, v, t, t50, per in rows]
    (HERE / "out" / "test.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
