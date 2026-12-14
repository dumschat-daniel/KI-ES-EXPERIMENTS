# Wichtigste Erkenntnisse (je eine Zeile, wird in steps.html übernommen)
Zahlen: mAP50-95 auf Validation, Val-GT immer Default-Labels. Differenzen zählen erst ab 2× Seed-Rauschen.

- **Nur semantische Masken, keine Instanzen:** Box = zusammenhängende Fläche je Klasse. Sich berührende Objekte einer Klasse (Autoreihen, Gruppen, Pfosten+Zaun) werden eine Box.
- **Labels: Default bleibt** (Closing 3×3, 8er-Nachbarschaft, min_area 100, min_side 4, kein Filter, kein Split). 20 Varianten getestet, keine signifikant besser.
- **Schlechter:** Closing 5×5 (−0,010 bei 10 Ep., −0,007 val / −0,010 test bei 40 Ep.), min_area 200 (−0,011), 4er-Nachbarschaft (−0,008). Zu starkes Verschmelzen oder Wegfiltern schadet.
- **Watershed-Instanz-Split schadet** (alle Klassen −0,029): künstliche Schnitte, oft visuell falsch.
- **`drop_border` schadet stark** (0,17 statt 0,27): 255 ist nicht nur Padding, sondern auch nicht unterstützte Objekte, die 51–59 % der Objekte berühren.
- **Auflösung ist der größte Trainingshebel:** gegenüber 1152: 640 −0,079, 960 −0,013, **1536 (hochskaliert) +0,036** (YOLO11n 0,322 nach 20 Ep. > 11n@1152 nach 40 Ep.). Kleine Objekte begrenzen alles – Konflikt mit eingebetteten Zielgeräten.
- **Modell (40 Ep.):** YOLO11n 0,298 · YOLO26n 0,297 · YOLO11s 0,337 · **YOLO26s 0,350** (2 Seeds; 10 M Params, 75 GFLOPs, 5,8 ms/Bild) · YOLO26m 0,385 (245 GFLOPs, 13,8 ms, 3 h Training). YOLO12n: kein Gewinn, doppelte Trainingszeit.
- **Hyperparameter:** SGD, Backbone-Freeze, `rect`, Mosaic aus, scale 0,9, cls 1,0 alle im Rauschen → Ultralytics-Defaults belassen. Freeze/`rect` sparen ~28 % Zeit.
- **Epochen:** 10 → 20 → 40 Ep. bei YOLO11n: 0,271 → 0,286 → 0,298 (flacht ab).
- **Test-Split (einmalig):** gleiche Rangfolge; YOLO26s 0,395 (mAP50 0,623), YOLO11n 0,323.
- **Ignore-Problem:** Manche Objekte (v. a. Personen) sind 255 und haben keine GT-Box → korrekte Detektionen zählen als FP. Vorhersagen mit ≥ 50 % 255 in der Box verwerfen: +0,01 mAP bei allen Modellen. Für die finale Evaluation empfohlen.
- **Deployment-Auflösung (Phase E, 20 Ep., mAP50-95 YOLO11n / YOLO26n):** 320: 0,103 / 0,113 · 416: 0,142 / 0,151 · 512: 0,171 / 0,185 · 640: 0,205 / 0,209 · 1152: 0,286 / 0,299 · 1536: 0,322 / 0,331. Keine Sättigung; YOLO26n bei kleiner Auflösung leicht besser.
- **Pro Klasse bei 320 px (YOLO26n):** Fahrzeug 0,28, Person 0,12, Fahrrad 0,06, Hindernis 0,06, **Ampel 0,04**. Unter 512 px sind Ampeln und Hindernisse praktisch nicht erkennbar; nur Fahrzeuge bleiben brauchbar.
- **Achtung bei kleiner Auflösung:** Die GT enthält weiterhin alle winzigen Objekte (bei 320 px oft < 2 px), die Metrik bestraft also Unmögliches. Für Embedded sinnvoller: nur relevante (nahe, große) Objekte labeln und bewerten.
- **Relevante Objekte (Schritt 11, ohne Neutraining):** Bewertet man nur nahe Objekte (untere Bildhälfte, Höhe ≥ 10 %), steigt mAP50-95 stark: YOLO26n 320 px 0,26 · 512 px 0,37 · 640 px 0,39 (100 Ep.: 0,43) · 1152 px 0,50; YOLO26s 1152 px 0,58. Für Embedded ist 512–640 px damit brauchbar; die „all“-Zahlen unterschätzen das deutlich.
- **Embedded-Tricks bringen wenig (Phase F, 320/416 px):** Klassen auf Person/Fahrzeug/Hindernis reduzieren: pro Klasse unverändert (±0,002). Unteren mittleren Ausschnitt (768×512) im Training nutzen: +0,005–0,009 gegenüber Vollbild-Modell auf denselben Crops (im Rauschen). Der Crop hilft nur, weil Objekte bei der Inferenz größer werden – das schafft auch das Vollbild-Modell.
- **Gleiches Rechenbudget (~21 GFLOPs): Auflösung schlägt Modellgröße.** YOLO26n @ 1152: 0,299 (nah 0,50) vs. YOLO26s @ 640: 0,258 (nah 0,44). Ist 640 px gesetzt, bringt 26s statt 26n aber +0,049 (3,8× GFLOPs).
- **Länger trainieren:** YOLO26n 640 px 100 statt 20 Ep.: 0,209 → 0,217; Plateau ab ~40 Ep. (0,212). Lohnt kaum.
- **Empfehlung:** Default-Labels, Ultralytics-Hyperparameter, 40 Ep. Server/Referenz: YOLO26s @ 1152. Smartphone: YOLO26n @ 640 (bzw. höchste Auflösung, die das Latenzbudget erlaubt); bewertet auf relevanten Objekten. Nicla Vision (≤ 320 px): nur große, nahe Objekte realistisch.
