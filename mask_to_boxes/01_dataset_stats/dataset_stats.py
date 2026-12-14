# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy", "opencv-python-headless", "pyyaml"]
# ///
"""Step 01: sanity-check the dataset and collect raw per-class component statistics (no closing)."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import IGNORE, OBJECT_CLASSES, SPLITS, components, image_for, load_mask, mask_paths, pmap  # noqa: E402

OUT = Path(__file__).parent / "out"


def analyze(mp: Path) -> dict:
    m = load_mask(mp)
    return {
        "shape": m.shape,
        "has_image": image_for(mp).exists(),
        "values": np.unique(m).tolist(),
        "pixels": np.bincount(m.ravel(), minlength=256),
        "comps": {c: components(m, c, close_kernel=1) for c in OBJECT_CLASSES},
    }


def main() -> None:
    OUT.mkdir(exist_ok=True)
    lines = ["# Step 01 - Dataset stats (raw components, 8-connectivity, no closing)", ""]
    for split in SPLITS:
        res = pmap(analyze, mask_paths(split))
        pix = np.sum([r["pixels"] for r in res], axis=0)
        lines += [
            f"## {split}",
            "",
            f"- pairs: {len(res)}, missing images: {sum(not r['has_image'] for r in res)}",
            f"- mask shapes: {sorted({r['shape'] for r in res})}",
            f"- mask values: {sorted({v for r in res for v in r['values']})}",
            f"- ignore (255) pixel share: {pix[IGNORE] / pix.sum():.2%}",
            f"- images without any object class: {sum(not any(r['comps'][c] for c in OBJECT_CLASSES) for r in res)}",
            "",
            "| class | pixel share | images | components | comps/img | area p10 | p50 | p90 | <50px | <200px | fill p50 |",
            "|---|---|---|---|---|---|---|---|---|---|---|",
        ]
        for c, name in OBJECT_CLASSES.items():
            comps = [k for r in res for k in r["comps"][c]]
            n_img = sum(bool(r["comps"][c]) for r in res)
            a = np.array([k.area for k in comps])
            f = np.array([k.fill for k in comps])
            lines.append(
                f"| {name} | {pix[c] / pix.sum():.2%} | {n_img} | {len(a)} | {len(a) / max(n_img, 1):.1f} | "
                f"{np.percentile(a, 10):.0f} | {np.percentile(a, 50):.0f} | {np.percentile(a, 90):.0f} | "
                f"{np.mean(a < 50):.0%} | {np.mean(a < 200):.0%} | {np.median(f):.2f} |"
            )
        lines.append("")
    report = "\n".join(lines)
    (OUT / "stats.md").write_text(report, encoding="utf-8")
    print(report)


if __name__ == "__main__":
    main()
