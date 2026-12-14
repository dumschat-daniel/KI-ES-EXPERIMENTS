# Step 04 - Min-area threshold (training, close=3, min_side=4)

Cell = boxes kept / share of class pixels covered by kept boxes.

| class | area>=0 | area>=25 | area>=50 | area>=100 | area>=200 | area>=400 |
|---|---|---|---|---|---|---|
| person | 3637 / 100.0% | 3470 / 99.9% | 3159 / 99.8% | 2697 / 99.5% | 2203 / 98.8% | 1690 / 97.4% |
| vehicle | 7202 / 100.0% | 7074 / 100.0% | 6779 / 100.0% | 6217 / 99.9% | 5469 / 99.7% | 4643 / 99.4% |
| bicycle | 1078 / 100.0% | 1037 / 100.0% | 958 / 99.9% | 825 / 99.7% | 672 / 99.1% | 517 / 98.1% |
| traffic_light | 2300 / 99.7% | 2184 / 99.5% | 1913 / 98.8% | 1530 / 96.9% | 1102 / 92.5% | 665 / 83.8% |
| obstacle | 16614 / 99.7% | 16113 / 99.6% | 15064 / 99.6% | 12949 / 99.3% | 10068 / 98.6% | 7415 / 97.3% |

Shorter box side of kept boxes (area >= 100), percentiles p10 / p50:

| class | @1152px width | @640px width |
|---|---|---|
| person | 11.0 / 24.0 | 6.1 / 13.3 |
| vehicle | 12.0 / 34.0 | 6.7 / 18.9 |
| bicycle | 11.0 / 27.0 | 6.1 / 15.0 |
| traffic_light | 9.0 / 16.0 | 5.0 / 8.9 |
| obstacle | 6.0 / 16.0 | 3.3 / 8.9 |