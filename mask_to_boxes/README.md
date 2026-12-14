# Mask -> Bounding Box (SENSATION-DS v2.1, 1152x768)

Derives YOLO detection labels for the object classes from the semantic masks.
Each step is self-contained: `cd <step> && uv run <script>.py` (deps via PEP 723 header).
All settings live in `configs/default.yaml` (options as comments next to each key).
See `steps.html` for a one-page overview.

## Sweeps (separate from the training pipeline)

```
uv run run.py configs/sweep/*.yaml        # finished runs are skipped; --overwrite to redo
uv run run.py --summary                   # rebuild runs/summary.md
```

- A variant file in `configs/sweep/` only holds overrides; it is deep-merged onto `default.yaml`.
- Each run writes `runs/<name>/`: `data/` (hard-linked images + labels), `samples/`, `train/`
  (Ultralytics output) and `run.yaml` (resolved config + label stats + metrics).
- Val GT comes from `eval.reference_config` by default, so mAP is comparable across runs.
  With `val_labels: self` the GT changes with the run and the numbers are not comparable.
- `runs/` is git-ignored. The dataset itself is only read.

| YOLO id | class | SENSATION mask id |
|---|---|---|
| 0 | person | 4 |
| 1 | vehicle | 5 |
| 2 | bicycle | 6 |
| 3 | traffic_light | 7 |
| 4 | obstacle | 8 |

## Steps

| Step | Script | Output | Result |
|---|---|---|---|
| 01 | `01_dataset_stats/dataset_stats.py` | `out/stats.md` | 2190/281/281 pairs, all 1152x768, values {0..8, 255}. 25-35 % of raw components < 50 px. Contact with 255 is the fit=pad border, harmless. |
| 02 | `02_fragments/fragments.py`, `merge_tradeoff.py` | `out/fragments.md`, `out/close_compare_*.jpg` | Closing re-joins fragments but also fuses neighbouring objects. k=3 has the best good/bad ratio; k=5 already glues extra parked cars together. **close_kernel = 3** |
| 03 | `03_obstacle_filter/show_obstacle_filter.py` | `out/*.jpg`, `out/conclusion.md` | Large low-fill obstacles are mostly poles fused with fences, i.e. real obstacles. **Filter off.** |
| 04 | `04_thresholds/thresholds.py` | `out/thresholds.md` | min_area = 100 px keeps 97-99.9 % of object pixels. **min_area = 100, min_side = 4** |
| 05 | `05_convert/mask_to_boxes.py [config]` | `<dataset>/<split>/labels/*.txt`, `out/summary.json`, `out/sensation_det.yaml` | Writes the labels. Verified with the Ultralytics loader (0 corrupt) and a 3-epoch YOLO11n run: mAP50 = 0.39. |

## Final label counts

| split | images | background | person | vehicle | bicycle | traffic_light | obstacle |
|---|---|---|---|---|---|---|---|
| training | 2190 | 89 | 2697 | 6217 | 825 | 1530 | 12949 |
| validation | 281 | 10 | 328 | 765 | 106 | 143 | 1619 |
| testing | 281 | 10 | 353 | 760 | 100 | 216 | 1651 |

## Known limitations

- **No instances:** touching objects of one class become one box (rows of parked cars, groups
  of people, pole + fence). This lowers mAP and makes targets inconsistent. Fixing it needs
  instance labels (e.g. the Mapillary Vistas originals, which we don't have).
- **Heterogeneous obstacle class:** poles, fences, bollards, manhole covers, signal gantries.
  Labeling differs by source (e.g. manhole covers are sometimes obstacle, sometimes background).
- **Small objects:** median shorter side is about 16 px for traffic_light/obstacle at 1152 px
  width but only about 9 px at 640. Train YOLO at native resolution (imgsz=1152, rect) or
  expect weak small-object recall.
- Boxes smaller than 100 px are dropped, so those tiny objects stay unlabeled in the image.

## Regenerate

```
cd 05_convert && uv run mask_to_boxes.py --overwrite
```
