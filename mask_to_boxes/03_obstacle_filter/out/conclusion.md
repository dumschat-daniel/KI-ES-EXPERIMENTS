# Step 03 - Obstacle fill/area filter: conclusion

Candidate rule: drop obstacle components with area > 5000 px and fill (area / box area) < 0.15.
With close kernel 3 this hits 101 components in training (262 borderline with fill 0.15-0.30).

`obstacle_dropped.jpg` shows these are mostly **poles fused with fences / guard rails** into one
component (plus a few signal gantries). They are real obstacles. Dropping them leaves unlabeled
positives in the image, which penalizes correct detections - worse than a loose box.
`obstacle_borderline_kept.jpg` shows that single tilted poles also have low fill, so fill is not a
reliable criterion for "not an obstacle".

Decision: filter **off** (`OBSTACLE_MAX_AREA_LOW_FILL = None` in `common.py`).
