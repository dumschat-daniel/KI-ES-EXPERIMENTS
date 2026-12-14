# Plan & log (autonomous session, started 2026-12-13 ~11:00)

Status: [x] done, [~] running, [ ] open. Results: `runs/summary.md`, overview: `steps.html`.
Baseline budget unless noted: YOLO11n, 10 epochs, imgsz 1152, val GT = default labels.
Seed noise (default, seeds 0/1/2) decides what counts as a real difference.

## A - Box generation
- [x] A1 close 1/3/5, min_area 50/100/200, low-fill filter on, seed 0/1
- [x] A2 conn4, cross3, ellipse5, drop_border, vehicle_noclose, small_classes_area50, seed 2
- [x] A3 instance splitting (step 07): +2-9 % boxes; visually mixed: some car rows / pole+fence split well, but also arbitrary cuts (person split at leg)
- [x] A4 split variants: all worse or within noise (all_r5 -0.029, all_r8 -0.017, person+vehicle -0.016, vehicle -0.008, obstacle -0.006)
- [x] A5 min_side 0/8, min_area 25: all within noise -> keep default labels

## B - Training parameters (on best label config)
- [x] B1 model: yolo11n / yolo12n / yolo26n / yolo11s (+ params, GFLOPs, latency)
- [x] B2 imgsz 640 / 960 / 1152, rect on/off
- [x] B3 freeze backbone, lr0, optimizer SGD vs AdamW
- [x] B4 augmentation: mosaic off, scale, fliplr, hsv

## C - Confirmation
- [x] C1 40 ep: 11n 0.298 (2 seeds), 26n 0.297, 11s 0.337, 26s 0.353; close5 -0.007 longer training (30-50 ep): best labels vs default labels - do label effects survive?
- [x] C2 step 09: trained C weights evaluated once on test (no retrain): 26s 0.395, 11n 0.323; same ranking
- [x] C3 step 10: ignore-aware eval (drop preds with >=50 % 255): +0.01 mAP for all models

## Findings (short, one line each)
- A1: all label variants within ~2x seed noise at 10 ep; close5 / min_area_200 lowest.
- 01b: 255 = padding (94 %) + interior ignore for unsupported objects (lamp heads, bike racks, sign faces) attached to objects.
- A4/A5: no label variant beats default; watershed split hurts. Phase B uses default labels.
- B: imgsz dominates (640 -0.079); yolo11s +0.036, yolo26n +0.019 at 11n cost; optimizer/aug/freeze/rect within noise.
- 08 viewer: `08_viewer/out/viewer.html` (rebuild: `uv run build_viewer.py`). Seen: people marked 255 in GT are detected by the model -> counted as FP, caps mAP.

## D - Follow-ups (running)
- [x] D1 imgsz 1536 (20 ep): 11n 0.322 (+0.036 vs 1152), 26n 0.331 (+0.032) -> small objects limit everything
- [x] D2 yolo26s seed 1: 0.347 (seed 0: 0.353) -> 0.350 +- 0.003
- [x] D3 yolo26m 40 ep: 0.385 (+0.035 vs 26s, 3.2x GFLOPs, 13.8 ms, 176 min)
- [ ] Idea (not run): ignore-aware eval in the Lightning module (mask out preds on 255) for comparable final numbers

## E - Deployment resolution (queued after D; user request)
Target devices (pitch): Galaxy A52s, Nicla Vision -> low input size. 20 ep, compare with b_base / b_img640 / b_yolo26n.
- [x] E1 yolo11n @ 320/416/512: 0.103 / 0.142 / 0.171
- [x] E2 yolo26n @ 320/416/512/640: 0.113 / 0.151 / 0.185 / 0.209; traffic light 0.04 at 320

## Resume (next session)
Stopped 2026-12-13 ~22:00. Finished runs are skipped, half-done run dirs are deleted automatically.
Suggested order (E first, it matters for the target devices):
  uv run run.py configs/sweep_e/*.yaml          # ~1 h
  uv run run.py configs/sweep_d/d_26s_s1.yaml   # ~1 h, optional
  uv run run.py configs/sweep_d/d_26m.yaml      # ~2 h, optional (wrong direction for embedded)
  uv run report.py

## F - Embedded follow-ups (2026-12-14, 3 h budget)
- [x] F1 step 11 relevant-GT eval (existing weights): near objects 26n 320/512/640/1152 = 0.26/0.37/0.39/0.50
- [x] F2 class reduction 3 cls @320: per-class unchanged
- [x] F3 crop lower-centre 768x512 @320/416 (data.crop option, step 12): training on crops +0.005-0.009 = noise
- [x] F4 yolo26n @640 100 ep: 0.217 (20 ep 0.209), plateau from ~40 ep
- [x] F5 equal GFLOPs: 26n@1152 0.299 (near 0.50) > 26s@640 0.258 (near 0.44); at fixed 640 26s +0.049 over 26n
- [ ] F6 50 hand-labelled German images: not on this machine (also only semantic masks per pitch) -> blocked

## Next ideas (not run)
- Ignore-aware + relevant-GT eval inside the Lightning module, so final numbers match these experiments.
- German GT images through step 05 + step 09/11 once available (domain shift).
- Nicla Vision: test <= 224 px and a detection head restricted to large objects.
