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
"""Generate labels for one or more configs into runs/<name>/ and evaluate each with a short YOLO training.

Fully separate from the training pipeline in project/: the dataset is only read; images are hard-linked
into runs/<name>/data/, labels are written next to them. Each run ends with runs/<name>/run.yaml
(resolved config + results); runs/summary.md compares all finished runs.

Usage:
    uv run run.py configs/sweep/*.yaml            # runs missing ones, skips finished
    uv run run.py configs/sweep/close5.yaml --overwrite
    uv run run.py --summary                        # only rebuild runs/summary.md
"""
from __future__ import annotations

import logging
import os
import random
import shutil
import sys
import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import CLASS_COLORS  # noqa: E402
from config import DEFAULT_CONFIG, EXP_ROOT, RunCfg, load_config, to_dict  # noqa: E402
from labels import crop_px, write_split_labels  # noqa: E402

logger = logging.getLogger("run")


def link_images(src: Path, dst: Path, crop: tuple[float, float, float, float] | None = None) -> None:
    dst.mkdir(parents=True, exist_ok=True)
    for p in src.iterdir():
        t = dst / p.name
        if t.exists():
            continue
        if crop is not None:  # cropped copy (same crop as the labels)
            img = cv2.imread(str(p))
            cv2.imwrite(str(t), img[crop_px(img.shape, crop)], [cv2.IMWRITE_JPEG_QUALITY, 95])
            continue
        try:
            os.link(p, t)  # hard link: no extra disk space, dataset stays untouched
        except OSError:
            shutil.copy2(p, t)


def label_stats(per_img: list[list[tuple[int, int, int]]], names: list[str]) -> dict[str, Any]:
    flat = np.array([b for img in per_img for b in img], dtype=np.int64).reshape(-1, 3)
    per_class = {}
    for i, n in enumerate(names):
        x = flat[flat[:, 0] == i]
        per_class[n] = {
            "boxes": len(x),
            "min_side_p10": float(np.percentile(x[:, 2], 10)) if len(x) else None,
            "min_side_p50": float(np.percentile(x[:, 2], 50)) if len(x) else None,
        }
    return {"images": len(per_img), "empty_images": sum(not img for img in per_img), "boxes": len(flat),
            "per_class": per_class}


def write_samples(img_dir: Path, label_dir: Path, out: Path, names: list[str], mask_ids: list[int], n: int) -> None:
    out.mkdir(parents=True, exist_ok=True)
    random.seed(0)
    for p in random.sample(sorted(img_dir.glob("*.jpg")), n):
        img = cv2.imread(str(p))
        h, w = img.shape[:2]
        for line in (label_dir / f"{p.stem}.txt").read_text().splitlines():
            c, cx, cy, bw, bh = line.split()
            cx, cy, bw, bh = float(cx) * w, float(cy) * h, float(bw) * w, float(bh) * h
            col = CLASS_COLORS.get(mask_ids[int(c)], (255, 255, 255))
            p1 = (round(cx - bw / 2), round(cy - bh / 2))
            cv2.rectangle(img, p1, (round(cx + bw / 2), round(cy + bh / 2)), col, 2)
            cv2.putText(img, names[int(c)], (p1[0], max(p1[1] - 3, 10)), cv2.FONT_HERSHEY_SIMPLEX, 0.45, col, 1)
        cv2.imwrite(str(out / p.name), img)


def train_eval(cfg: RunCfg, data_yaml: Path, run_dir: Path) -> dict[str, Any]:
    from ultralytics import YOLO

    weights = EXP_ROOT / "weights"
    weights.mkdir(exist_ok=True)
    cwd = Path.cwd()
    os.chdir(weights)  # Ultralytics downloads weights (incl. AMP-check model) into cwd
    try:
        e = cfg.eval
        t0 = time.time()
        r = YOLO(e.model).train(
            data=str(data_yaml), epochs=e.epochs, imgsz=e.imgsz, rect=e.rect, batch=e.batch, seed=e.seed,
            deterministic=True, workers=e.workers, device=e.device, project=str(run_dir), name="train",
            exist_ok=True, plots=False, verbose=False, **e.train_args,
        )
        from ultralytics.utils.torch_utils import get_flops, get_num_params

        best = YOLO(str(run_dir / "train" / "weights" / "best.pt")).model
        n_params, gflops = get_num_params(best), get_flops(best, [e.imgsz, e.imgsz])
    finally:
        os.chdir(cwd)
    names = list(cfg.classes.values())
    ap50 = r.box.all_ap[:, 0] if len(r.box.all_ap) else []
    per_class = {n: {"ap50_95": 0.0, "ap50": 0.0} for n in names}
    for k, ci in enumerate(r.box.ap_class_index):
        per_class[names[int(ci)]] = {"ap50_95": round(float(r.box.ap[k]), 4), "ap50": round(float(ap50[k]), 4)}
    return {
        "map50_95": round(float(r.box.map), 4),
        "map50": round(float(r.box.map50), 4),
        "precision": round(float(r.box.mp), 4),
        "recall": round(float(r.box.mr), 4),
        "per_class": per_class,
        "train_minutes": round((time.time() - t0) / 60, 1),
        "params_m": round(n_params / 1e6, 2),
        "gflops_at_imgsz": round(float(gflops), 1),
        "inference_ms_per_img": round(float(r.speed["inference"]), 2),
    }


def run(variant: Path, overwrite: bool) -> None:
    cfg = load_config(variant)
    run_dir = cfg.output.runs_dir / cfg.name
    if (run_dir / "run.yaml").exists() and not overwrite:
        logger.info(f"[{cfg.name}] finished already, skipping (use --overwrite)")
        return
    if run_dir.exists():
        shutil.rmtree(run_dir)
    logger.info(f"[{cfg.name}] start")
    names, mask_ids = list(cfg.classes.values()), list(cfg.classes)
    data = run_dir / "data"

    val_cfg = load_config(cfg.eval.reference_config) if cfg.eval.val_labels == "reference" else cfg
    if val_cfg.classes != cfg.classes:
        raise ValueError("reference_config must use the same classes as the run")
    results: dict[str, Any] = {"labels": {}}
    for role, split, lcfg in (("train", cfg.data.train_split, cfg), ("val", cfg.data.val_split, val_cfg)):
        link_images(cfg.data.root / split / "images", data / role / "images", cfg.data.crop)
        per_img = write_split_labels(lcfg, split, data / role / "labels", cfg.data.crop)
        results["labels"][role] = {"split": split, "label_config": lcfg.name, **label_stats(per_img, names)}
        write_samples(data / role / "images", data / role / "labels", run_dir / "samples" / role, names, mask_ids,
                      cfg.output.n_samples)
        logger.info(f"[{cfg.name}] {role}: {results['labels'][role]['boxes']} boxes")

    data_yaml = data / "data.yaml"
    data_yaml.write_text(yaml.safe_dump({"path": data.as_posix(), "train": "train/images", "val": "val/images",
                                         "names": dict(enumerate(names))}, sort_keys=False), encoding="utf-8")
    if cfg.eval.enabled:
        results["eval"] = train_eval(cfg, data_yaml, run_dir)
        logger.info(f"[{cfg.name}] mAP50={results['eval']['map50']} mAP50-95={results['eval']['map50_95']}")

    out = {"config": to_dict(cfg), "variant_file": str(variant), "results": results}
    (run_dir / "run.yaml").write_text(yaml.safe_dump(out, sort_keys=False, allow_unicode=True), encoding="utf-8")


def _diff(cfg: dict[str, Any], ref: dict[str, Any], prefix: str = "") -> list[str]:
    out = []
    for k, v in cfg.items():
        if k == "name":
            continue
        r = ref.get(k)
        if isinstance(v, dict) and isinstance(r, dict):
            out += _diff(v, r, f"{prefix}{k}.")
        elif v != r:
            if isinstance(v, dict):  # e.g. per_class overrides: hide unset (None) fields
                v = {kk: vv for kk, vv in v.items() if vv is not None}
            out.append(f"{prefix}{k}={v}")
    return out


def write_summary(runs_dir: Path) -> None:
    ref = to_dict(load_config(DEFAULT_CONFIG))
    rows = []
    for f in sorted(runs_dir.glob("*/run.yaml")):
        d = yaml.safe_load(f.read_text(encoding="utf-8"))
        rows.append(d)
    if not rows:
        return
    names = list(rows[0]["config"]["classes"].values())
    lines = [
        "# Sweep summary",
        "",
        "Val GT per run in column 'val GT' (runs with the same val GT are comparable). AP columns = AP50-95.",
        "",
        "| run | changes vs default | train boxes | val GT | mAP50 | mAP50-95 | P | R | "
        + " | ".join(names) + " | min |",
        "|---|---|---|---|---|---|---|---|" + "---|" * (len(names) + 1),
    ]
    for d in sorted(rows, key=lambda d: -d["results"].get("eval", {}).get("map50_95", -1)):
        res, ev = d["results"], d["results"].get("eval", {})
        pc = ev.get("per_class", {})
        lines.append(
            f"| {d['config']['name']} | {', '.join(_diff(d['config'], ref)) or '-'} | {res['labels']['train']['boxes']} | "
            f"{res['labels']['val']['label_config']} | {ev.get('map50', '-')} | {ev.get('map50_95', '-')} | "
            f"{ev.get('precision', '-')} | {ev.get('recall', '-')} | "
            + " | ".join(str(pc.get(n, {}).get("ap50_95", "-")) for n in names)
            + f" | {ev.get('train_minutes', '-')} |"
        )
    (runs_dir / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", datefmt="%H:%M:%S")
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    if "--summary" not in sys.argv:
        for a in args or [str(DEFAULT_CONFIG)]:
            run(Path(a).resolve(), overwrite="--overwrite" in sys.argv)
    write_summary(load_config(DEFAULT_CONFIG).output.runs_dir)


if __name__ == "__main__":
    main()
