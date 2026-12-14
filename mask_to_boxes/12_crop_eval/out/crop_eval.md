# Step 12 - Crop: inference-only vs. training+inference (cropped validation set)

| Crop-Datensatz | Modell | trainiert auf | imgsz | mAP50-95 | mAP50 | person | vehicle | bicycle | traffic_light | obstacle |
|---|---|---|---|---|---|---|---|---|---|---|
| f_26n_img320_crop | e_26n_img320 | Vollbild | 320 | 0.1326 | 0.2587 | 0.1976 | 0.2936 | 0.0862 | 0.0120 | 0.0736 |
| f_26n_img320_crop | f_26n_img320_crop | Crop | 320 | 0.1379 | 0.2614 | 0.1871 | 0.2846 | 0.1203 | 0.0177 | 0.0798 |
| f_26n_img416_crop | e_26n_img416 | Vollbild | 416 | 0.1603 | 0.3028 | 0.2249 | 0.3372 | 0.1102 | 0.0200 | 0.1094 |
| f_26n_img416_crop | f_26n_img416_crop | Crop | 416 | 0.1695 | 0.3177 | 0.2484 | 0.3362 | 0.1393 | 0.0150 | 0.1087 |
