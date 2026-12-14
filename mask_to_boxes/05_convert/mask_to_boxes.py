# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy", "opencv-python-headless", "pyyaml", "pydantic>=2"]
# ///
"""Step 05: export labels for training: <DATA_ROOT>/<split>/labels/<stem>.txt (Ultralytics layout).

This is the only script that writes into the dataset. Settings come from a config
(default: configs/default.yaml; pass a sweep file to export a different variant).

Usage: uv run mask_to_boxes.py [configs/sweep/<variant>.yaml] [--overwrite]
"""
from __future__ import annotations

import json
import logging
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from config import load_config, to_dict  # noqa: E402
from labels import write_split_labels  # noqa: E402

logger = logging.getLogger("mask_to_boxes")
OUT = Path(__file__).parent / "out"
SPLITS = ("training", "validation", "testing")


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    cfg = load_config(Path(args[0]).resolve() if args else None)
    for split in SPLITS:
        d = cfg.data.root / split / "labels"
        if d.exists() and any(d.glob("*.txt")) and "--overwrite" not in sys.argv:
            raise SystemExit(f"{d} is not empty. Re-run with --overwrite to regenerate.")

    names = list(cfg.classes.values())
    summary: dict = {"config": to_dict(cfg), "splits": {}}
    for split in SPLITS:
        per_img = write_split_labels(cfg, split, cfg.data.root / split / "labels")
        counts = np.bincount([b[0] for img in per_img for b in img], minlength=len(names))
        summary["splits"][split] = {
            "images": len(per_img),
            "empty_images": sum(not img for img in per_img),
            "boxes": int(counts.sum()),
            "boxes_per_class": dict(zip(names, map(int, counts), strict=True)),
        }
        logger.info(f"{split}: {summary['splits'][split]}")
        (cfg.data.root / split / "labels.cache").unlink(missing_ok=True)  # stale Ultralytics cache

    OUT.mkdir(exist_ok=True)
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    yaml_lines = [f"path: {cfg.data.root.as_posix()}", "train: training/images", "val: validation/images",
                  "test: testing/images", "names:"] + [f"  {i}: {n}" for i, n in enumerate(names)]
    (OUT / "sensation_det.yaml").write_text("\n".join(yaml_lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
