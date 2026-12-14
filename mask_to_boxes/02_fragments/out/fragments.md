# Step 02 - Fragments & closing (training split)

Small = component area < 50 px. 'near big' = within ~5 px of a >= 50 px blob of the same class.

| class | small | small near big | comps close=1 | comps close=3 | comps close=5 | comps close=7 |
|---|---|---|---|---|---|---|
| person | 1079 | 307 (28%) | 4402 | 3952 | 3608 | 3367 |
| vehicle | 1625 | 787 (48%) | 8880 | 7832 | 6915 | 6328 |
| bicycle | 383 | 143 (37%) | 1366 | 1239 | 1124 | 1043 |
| traffic_light | 865 | 131 (15%) | 2863 | 2605 | 2435 | 2311 |
| obstacle | 9182 | 2411 (26%) | 26244 | 23769 | 21579 | 19642 |

## Closing trade-off (training)

good = fragments merged into an object; bad = extra objects (>= 200 px each) fused into one.

| class | k=3 good / bad | k=5 good / bad | k=7 good / bad |
|---|---|---|---|
| person | 367 / 83 | 614 / 180 | 773 / 262 |
| vehicle | 802 / 246 | 1406 / 559 | 1738 / 814 |
| bicycle | 114 / 13 | 210 / 32 | 269 / 54 |
| traffic_light | 222 / 36 | 363 / 65 | 458 / 94 |
| obstacle | 2179 / 296 | 4023 / 642 | 5614 / 988 |
