# Step 07 - Instance splitting (distance-transform watershed)

400 random training images, close=3, min_marker=30 px, boxes >= 100 px counted.

| class | boxes before | r=3 | r=5 | r=8 | r=12 |
|---|---|---|---|---|---|
| person | 523 | 551 (+5%) | 571 (+9%) | 569 (+9%) | 563 (+8%) |
| vehicle | 1080 | 1100 (+2%) | 1134 (+5%) | 1139 (+5%) | 1129 (+5%) |
| bicycle | 126 | 137 (+9%) | 137 (+9%) | 136 (+8%) | 132 (+5%) |
| traffic_light | 301 | 296 (-2%) | 305 (+1%) | 304 (+1%) | 308 (+2%) |
| obstacle | 2450 | 2580 (+5%) | 2556 (+4%) | 2544 (+4%) | 2515 (+3%) |