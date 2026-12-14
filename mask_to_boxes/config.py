"""Run configuration: configs/default.yaml deep-merged with an optional variant file."""
from __future__ import annotations

from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field

EXP_ROOT = Path(__file__).resolve().parent
DEFAULT_CONFIG = EXP_ROOT / "configs" / "default.yaml"


class Strict(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class DataCfg(Strict):
    root: Path
    train_split: str
    val_split: str
    crop: tuple[float, float, float, float] | None = None  # (x0, y0, x1, y1) as image fractions; None = full image


class LowFillCfg(Strict):
    enabled: bool
    classes: list[int]
    min_area: int
    max_fill: float


class ClassOverride(Strict):
    close_kernel: int | None = None
    connectivity: Literal[4, 8] | None = None
    min_area: int | None = None
    min_side: int | None = None
    split_radius: float | None = None


class LabelCfg(Strict):
    close_kernel: int = Field(ge=1)
    close_shape: Literal["rect", "ellipse", "cross"]
    connectivity: Literal[4, 8]
    min_area: int = Field(ge=0)
    min_side: int = Field(ge=0)
    drop_border_truncated: bool
    low_fill_filter: LowFillCfg
    split_radius: float = 0.0  # 0 = off; > 0: watershed split of fused blobs (step 07)
    split_min_marker: int = 30
    per_class: dict[int, ClassOverride]

    def for_class(self, cls: int) -> LabelCfg:
        o = self.per_class.get(cls)
        return self.model_copy(update=o.model_dump(exclude_none=True)) if o else self


class EvalCfg(Strict):
    enabled: bool
    val_labels: Literal["reference", "self"]
    reference_config: Path
    model: str
    epochs: int
    imgsz: int
    rect: bool
    batch: int
    seed: int
    workers: int
    device: int | str
    train_args: dict[str, Any] = Field(default_factory=dict)  # passed through to Ultralytics train()


class OutputCfg(Strict):
    runs_dir: Path
    n_samples: int


class RunCfg(Strict):
    name: str
    data: DataCfg
    classes: dict[int, str]
    labels: LabelCfg
    eval: EvalCfg
    output: OutputCfg

    @property
    def yolo_id(self) -> dict[int, int]:
        return {mask_id: i for i, mask_id in enumerate(self.classes)}


def _deep_merge(base: dict[str, Any], over: dict[str, Any]) -> dict[str, Any]:
    out = dict(base)
    for k, v in over.items():
        out[k] = _deep_merge(out[k], v) if isinstance(v, dict) and isinstance(out.get(k), dict) and v else v
    return out


def _resolve(p: Path) -> Path:
    return p if p.is_absolute() else (EXP_ROOT / p).resolve()


def load_config(variant: Path | None = None) -> RunCfg:
    raw = yaml.safe_load(DEFAULT_CONFIG.read_text(encoding="utf-8"))
    if variant is not None and variant.resolve() != DEFAULT_CONFIG:
        raw = _deep_merge(raw, yaml.safe_load(variant.read_text(encoding="utf-8")) or {})
    raw["classes"] = {k: v for k, v in raw["classes"].items() if v is not None}  # `6: null` in a variant drops a class
    cfg = RunCfg.model_validate(raw)
    return cfg.model_copy(update={
        "data": cfg.data.model_copy(update={"root": _resolve(cfg.data.root)}),
        "eval": cfg.eval.model_copy(update={"reference_config": _resolve(cfg.eval.reference_config)}),
        "output": cfg.output.model_copy(update={"runs_dir": _resolve(cfg.output.runs_dir)}),
    })


def to_dict(cfg: RunCfg) -> dict[str, Any]:
    return cfg.model_dump(mode="json")
