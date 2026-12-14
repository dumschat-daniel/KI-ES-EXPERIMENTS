"""Shared helpers for the mask -> bounding box experiments on SENSATION-DS."""
from __future__ import annotations

from collections.abc import Callable, Iterable
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import TypeVar

import cv2
import numpy as np
import yaml

DATA_ROOT = Path(__file__).resolve().parents[2] / "sensation_ds_v2_1_1152x768"
SPLITS = ("training", "validation", "testing")
OBJECT_CLASSES = {4: "person", 5: "vehicle", 6: "bicycle", 7: "traffic_light", 8: "obstacle"}
IGNORE = 255

# YOLO class id (contiguous) <- SENSATION mask id
YOLO_ID = {mask_id: i for i, mask_id in enumerate(OBJECT_CLASSES)}

# BGR colors for overlays
CLASS_COLORS = {4: (60, 20, 220), 5: (255, 0, 0), 6: (255, 0, 255), 7: (0, 165, 255), 8: (0, 255, 255)}

T = TypeVar("T")
R = TypeVar("R")


@dataclass(frozen=True)
class Component:
    cls: int  # SENSATION mask id
    x: int
    y: int
    w: int
    h: int
    area: int  # pixel count of the component

    @property
    def fill(self) -> float:
        return self.area / (self.w * self.h)


def mask_paths(split: str) -> list[Path]:
    return sorted((DATA_ROOT / split / "masks").glob("*.png"))


def image_for(mask_path: Path) -> Path:
    return mask_path.parent.parent / "images" / f"{mask_path.stem}.jpg"


def load_mask(path: Path) -> np.ndarray:
    return cv2.imread(str(path), cv2.IMREAD_UNCHANGED)


def components(mask: np.ndarray, cls: int, close_kernel: int = 5) -> list[Component]:
    """Connected components (8-conn) of one class, optionally after morphological closing."""
    binary = (mask == cls).astype(np.uint8)
    if close_kernel > 1:
        binary = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, np.ones((close_kernel, close_kernel), np.uint8))
    stats = cv2.connectedComponentsWithStats(binary, connectivity=8)[2][1:]
    return [Component(cls, *map(int, s)) for s in stats]


def pmap(fn: Callable[[T], R], items: Iterable[T]) -> list[R]:
    """Parallel map over processes (fn must be a module-level function)."""
    with ProcessPoolExecutor() as ex:
        return list(ex.map(fn, items, chunksize=16))

# Pipeline parameters for the analysis steps come from configs/default.yaml (single source of truth)
_LABELS = yaml.safe_load((Path(__file__).resolve().parent / "configs" / "default.yaml").read_text(encoding="utf-8"))["labels"]
CLOSE_KERNEL: int = _LABELS["close_kernel"]
MIN_SIDE: int = _LABELS["min_side"]
