# Wichtigste Erkenntnisse (je eine Zeile, wird in steps.html übernommen)
Zahlen: mAP50-95 auf Validation, Val-GT immer Default-Labels. Differenzen zählen erst ab 2× Seed-Rauschen.

- **Nur semantische Masken, keine Instanzen:** Box = zusammenhängende Fläche je Klasse. Sich berührende Objekte einer Klasse (Autoreihen, Gruppen, Pfosten+Zaun) werden eine Box.
- **Labels: Default bleibt** (Closing 3×3, 8er-Nachbarschaft, min_area 100, min_side 4, kein Filter, kein Split). 20 Varianten getestet, keine signifikant besser.
- **Schlechter:** Closing 5×5 (−0,010 bei 10 Ep., −0,007 val / −0,010 test bei 40 Ep.), min_area 200 (−0,011), 4er-Nachbarschaft (−0,008). Zu starkes Verschmelzen oder Wegfiltern schadet.
- **Watershed-Instanz-Split schadet** (alle Klassen −0,029): künstliche Schnitte, oft visuell falsch.
- **`drop_border` schadet stark** (0,17 statt 0,27): 255 ist nicht nur Padding, sondern auch nicht unterstützte Objekte, die 51–59 % der Objekte berühren.
- **Auflösung ist der größte Trainingshebel:** gegenüber 1152: 640 −0,079, 960 −0,013, **1536 (hochskaliert) +0,036** (YOLO11n 0,322 nach 20 Ep. > 11n@1152 nach 40 Ep.). Kleine Objekte begrenzen alles – Konflikt mit eingebetteten Zielgeräten.
- **Modell (40 Ep.):** YOLO11n 0,298 · YOLO26n 0,297 · YOLO11s 0,337 · **YOLO26s 0,353** (10 M Params, 75 GFLOPs, 5,8 ms/Bild). YOLO12n: kein Gewinn, doppelte Trainingszeit.
- **Hyperparameter:** SGD, Backbone-Freeze, `rect`, Mosaic aus, scale 0,9, cls 1,0 alle im Rauschen → Ultralytics-Defaults belassen. Freeze/`rect` sparen ~28 % Zeit.
- **Epochen:** 10 → 20 → 40 Ep. bei YOLO11n: 0,271 → 0,286 → 0,298 (flacht ab).
- **Test-Split (einmalig):** gleiche Rangfolge; YOLO26s 0,395 (mAP50 0,623), YOLO11n 0,323.
- **Ignore-Problem:** Manche Objekte (v. a. Personen) sind 255 und haben keine GT-Box → korrekte Detektionen zählen als FP. Vorhersagen mit ≥ 50 % 255 in der Box verwerfen: +0,01 mAP bei allen Modellen. Für die finale Evaluation empfohlen.
- **Empfehlung:** Default-Labels, imgsz 1152, YOLO26s (bzw. 11n/26n bei engem Latenzbudget), Ultralytics-Hyperparameter.
