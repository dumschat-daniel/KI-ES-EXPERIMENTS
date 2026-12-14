"""Config-driven conversion of semantic masks into YOLO boxes."""
from __future__ import annotations

from dataclasses import dataclass
from functools import partial
from pathlib import Path

import cv2
import numpy as np

from common import IGNORE, load_mask, pmap
from config import LabelCfg, RunCfg

_SHAPES = {"rect": cv2.MORPH_RECT, "ellipse": cv2.MORPH_ELLIPSE, "cross": cv2.MORPH_CROSS}


@dataclass(frozen=True)
class Box:
    cls: int  # mask id
    x: int
    y: int
    w: int
    h: int
    area: int


def _keep(b: Box, cfg: LabelCfg, touches_ignore: bool) -> bool:
    if b.area < cfg.min_area or min(b.w, b.h) < cfg.min_side:
        return False
    if cfg.drop_border_truncated and touches_ignore:
        return False
    lf = cfg.low_fill_filter
    if lf.enabled and b.cls in lf.classes and b.area > lf.min_area and b.area / (b.w * b.h) < lf.max_fill:
        return False
    return True


def split_labels(binary: np.ndarray, r: float, min_marker: int, connectivity: int) -> tuple[int, np.ndarray]:
    """Distance-transform watershed: blobs with >= 2 cores (dist > r) are split, others stay whole."""
    n_cc, cc = cv2.connectedComponents(binary, connectivity=connectivity)
    dist = cv2.distanceTransform(binary, cv2.DIST_L2, 5)
    n_m, mk = cv2.connectedComponents((dist > r).astype(np.uint8), connectivity=8)
    markers = np.zeros(binary.shape, np.int32)
    markers[binary == 0] = 1
    sizes = np.bincount(mk.ravel(), minlength=n_m)
    has_marker = np.zeros(n_cc, bool)
    nxt = 2
    for m in range(1, n_m):
        if sizes[m] >= min_marker:
            sel = mk == m
            markers[sel] = nxt
            has_marker[cc[sel][0]] = True
            nxt += 1
    for c in np.flatnonzero(~has_marker[1:]) + 1:
        markers[cc == c] = nxt
        nxt += 1
    relief = 255 - cv2.normalize(dist, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    ws = cv2.watershed(cv2.cvtColor(relief, cv2.COLOR_GRAY2BGR), markers)
    ws[(ws <= 1) | (binary == 0)] = 0
    ws[ws > 0] -= 1
    return nxt - 1, ws


def _stats(lab: np.ndarray, n: int) -> np.ndarray:
    """cv2-style stats (x, y, w, h, area) per label 1..n-1 from a label image."""
    out = np.zeros((n, 5), np.int64)
    for i in range(1, n):
        ys, xs = np.nonzero(lab == i)
        if len(xs):
            out[i] = (xs.min(), ys.min(), xs.max() - xs.min() + 1, ys.max() - ys.min() + 1, len(xs))
    return out


def boxes_for(mask: np.ndarray, classes: list[int], cfg: LabelCfg) -> list[Box]:
    ignore = (mask == IGNORE).astype(np.uint8) if cfg.drop_border_truncated else None
    out = []
    for c in classes:
        ccfg = cfg.for_class(c)
        binary = (mask == c).astype(np.uint8)
        if not binary.any():
            continue
        if ccfg.close_kernel > 1:
            k = cv2.getStructuringElement(_SHAPES[ccfg.close_shape], (ccfg.close_kernel, ccfg.close_kernel))
            binary = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, k)
        if ccfg.split_radius > 0:
            n, lab = split_labels(binary, ccfg.split_radius, ccfg.split_min_marker, ccfg.connectivity)
            stats = _stats(lab, n)
        else:
            n, lab, stats, _ = cv2.connectedComponentsWithStats(binary, connectivity=ccfg.connectivity)
        if ignore is not None:
            near_ignore = cv2.dilate(ignore, np.ones((3, 3), np.uint8)).astype(bool)
            touching = set(np.unique(lab[near_ignore & (lab > 0)]).tolist())
        else:
            touching = set()
        for i in range(1, n):
            if stats[i, 4] == 0:
                continue
            b = Box(c, *map(int, stats[i]))
            if _keep(b, ccfg, i in touching):
                out.append(b)
    return out


def yolo_lines(boxes: list[Box], yolo_id: dict[int, int], img_w: int, img_h: int) -> str:
    return "".join(
        f"{yolo_id[b.cls]} {(b.x + b.w / 2) / img_w:.6f} {(b.y + b.h / 2) / img_h:.6f} "
        f"{b.w / img_w:.6f} {b.h / img_h:.6f}\n"
        for b in boxes
    )


def crop_px(shape: tuple[int, ...], crop: tuple[float, float, float, float] | None) -> tuple[slice, slice]:
    h, w = shape[:2]
    if crop is None:
        return slice(0, h), slice(0, w)
    x0, y0, x1, y1 = crop
    return slice(round(y0 * h), round(y1 * h)), slice(round(x0 * w), round(x1 * w))


def _convert_one(mask_path: Path, label_dir: Path, cfg: RunCfg,
                 crop: tuple[float, float, float, float] | None = None) -> list[tuple[int, int, int]]:
    m = load_mask(mask_path)
    m = m[crop_px(m.shape, crop)]
    h, w = m.shape
    boxes = boxes_for(m, list(cfg.classes), cfg.labels)
    (label_dir / f"{mask_path.stem}.txt").write_text(yolo_lines(boxes, cfg.yolo_id, w, h), encoding="utf-8")
    return [(cfg.yolo_id[b.cls], b.area, min(b.w, b.h)) for b in boxes]


def write_split_labels(cfg: RunCfg, split: str, label_dir: Path,
                       crop: tuple[float, float, float, float] | None = None) -> list[list[tuple[int, int, int]]]:
    """Write one YOLO label file per mask (optionally cropped); returns (yolo_cls, area, min_side) per box."""
    label_dir.mkdir(parents=True, exist_ok=True)
    masks = sorted((cfg.data.root / split / "masks").glob("*.png"))
    return pmap(partial(_convert_one, label_dir=label_dir, cfg=cfg, crop=crop), masks)
