# Step 01 - Dataset stats (raw components, 8-connectivity, no closing)

## training

- pairs: 2190, missing images: 0
- mask shapes: [(768, 1152)]
- mask values: [0, 1, 2, 3, 4, 5, 6, 7, 8, 255]
- ignore (255) pixel share: 19.93%
- images without any object class: 85

| class | pixel share | images | components | comps/img | area p10 | p50 | p90 | <50px | <200px | fill p50 |
|---|---|---|---|---|---|---|---|---|---|---|
| person | 0.54% | 1043 | 4402 | 4.2 | 15 | 210 | 4522 | 25% | 49% | 0.62 |
| vehicle | 3.33% | 1833 | 8880 | 4.8 | 17 | 487 | 16384 | 18% | 36% | 0.73 |
| bicycle | 0.22% | 527 | 1366 | 2.6 | 6 | 193 | 5434 | 28% | 51% | 0.61 |
| traffic_light | 0.07% | 471 | 2863 | 6.1 | 14 | 120 | 956 | 30% | 61% | 0.81 |
| obstacle | 3.03% | 1926 | 26244 | 13.6 | 6 | 109 | 2617 | 35% | 61% | 0.68 |

## validation

- pairs: 281, missing images: 0
- mask shapes: [(768, 1152)]
- mask values: [0, 1, 2, 3, 4, 5, 6, 7, 8, 255]
- ignore (255) pixel share: 19.21%
- images without any object class: 9

| class | pixel share | images | components | comps/img | area p10 | p50 | p90 | <50px | <200px | fill p50 |
|---|---|---|---|---|---|---|---|---|---|---|
| person | 0.42% | 122 | 595 | 4.9 | 11 | 153 | 2381 | 27% | 57% | 0.61 |
| vehicle | 3.12% | 231 | 1109 | 4.8 | 15 | 493 | 15531 | 19% | 37% | 0.73 |
| bicycle | 0.21% | 69 | 181 | 2.6 | 6 | 228 | 5520 | 29% | 48% | 0.61 |
| traffic_light | 0.05% | 58 | 299 | 5.2 | 9 | 90 | 1174 | 37% | 65% | 0.82 |
| obstacle | 3.09% | 249 | 3424 | 13.8 | 7 | 100 | 2204 | 37% | 63% | 0.70 |

## testing

- pairs: 281, missing images: 0
- mask shapes: [(768, 1152)]
- mask values: [0, 1, 2, 3, 4, 5, 6, 7, 8, 255]
- ignore (255) pixel share: 19.11%
- images without any object class: 10

| class | pixel share | images | components | comps/img | area p10 | p50 | p90 | <50px | <200px | fill p50 |
|---|---|---|---|---|---|---|---|---|---|---|
| person | 0.74% | 129 | 546 | 4.2 | 13 | 234 | 5033 | 23% | 47% | 0.60 |
| vehicle | 3.25% | 235 | 1088 | 4.6 | 18 | 439 | 15844 | 19% | 38% | 0.73 |
| bicycle | 0.31% | 64 | 173 | 2.7 | 5 | 161 | 8181 | 31% | 54% | 0.66 |
| traffic_light | 0.09% | 59 | 361 | 6.1 | 20 | 157 | 1474 | 25% | 55% | 0.81 |
| obstacle | 3.36% | 247 | 3396 | 13.7 | 5 | 106 | 2605 | 35% | 62% | 0.68 |

## What 255 marks (training)

- padding (255 connected to image border, incl. ignore regions reaching the border): 94% of 255 px
- interior ignore regions: 6% of 255 px

| class | boxes (>=100 px) | touch border-255 | touch interior 255 |
|---|---|---|---|
| person | 2697 | 12% | 58% |
| vehicle | 6217 | 21% | 51% |
| bicycle | 825 | 19% | 51% |
| traffic_light | 1532 | 5% | 29% |
| obstacle | 13272 | 21% | 59% |
