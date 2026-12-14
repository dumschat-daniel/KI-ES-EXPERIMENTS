# KI-ES experiments

Experiments for the KI-ES project, kept separate from the training pipeline (`KI-ES/project`, own repo).

| Folder | Content |
|---|---|
| `mask_to_boxes/` | Derive YOLO bounding boxes from SENSATION semantic masks; label-variant and training sweeps. Overview: `mask_to_boxes/steps.html`, findings: `mask_to_boxes/findings.md`, plan/log: `mask_to_boxes/PLAN.md` |

Not tracked: dataset, model weights (`*.pt`), hard-linked run data, verbose logs. Every run's config and results are in `mask_to_boxes/runs/<name>/run.yaml`.
