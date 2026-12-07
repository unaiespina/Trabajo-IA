# Lab 3 — Phase 2 Baseline Results

## Setup

We predict `cnt`, the total hourly rental count, with Ridge regression. We remove `casual` and `registered` because together they equal the target, and remove `instant` because it is a row ID. We omit `atemp` from the baseline because it overlaps with `temp). We use calendar/weather categories, normalized temperature, humidity, and wind speed; derive hour sine/cosine and a rush-hour flag; and use the date only for sorting and splitting.

The chronological split keeps all observations from a date together:

| Partition | Dates | Rows |
| --- | --- | ---: |
| Train | 2011-01-01 to 2012-05-25 | 12,139 |
| Validation | 2012-05-26 to 2012-08-06 | 1,752 |
| Test | 2012-08-07 onward | 3,488 |

We compare Ridge `alpha` values 0.1, 1, 10, and 100 using validation MAE, select the lowest MAE, refit on train plus validation, then evaluate once on the held-out test period. `alpha=100) was selected (validation MAE 115.10 rentals/hour). Predictions are clipped at zero because demand cannot be negative.

## Held-out performance

| Metric | Test result | Interpretation |
| --- | ---: | --- |
| MAE | **104.30 rentals/hour** | Average absolute miss in bike counts |
| RMSE | **141.58 rentals/hour** | Gives larger misses more weight |
| R² | **0.5877** | Context only; MAE is the primary metric |

The errors are substantial for hourly operations. The model captures broad calendar and weather structure but is not accurate enough to treat each hourly estimate as a precise inventory requirement.

## Error analysis

The largest absolute errors in the test set are all underpredictions during working-day commute periods:

| Date and hour | Actual | Predicted | Error | Weather |
| --- | ---: | ---: | ---: | --- |
| 2012-10-18 08:00 | 834 | 326 | -508 | Clear/few clouds |
| 2012-10-17 08:00 | 817 | 315 | -502 | Mist/cloudy |
| 2012-09-12 18:00 | 977 | 484 | -493 | Clear/few clouds |

These examples show that the model misses some high commute peaks even though it has a rush-hour feature. A likely explanation is that a regularized linear model smooths the largest peaks and lacks lagged demand or station-level information; the examples support that interpretation but do not prove the cause.

## Limitation

This model is trained on one city and two years of historical data. It has no station-level or recent-demand inputs and systematically underpredicts some later weekday commute peaks. It should not be used to set current inventory or transferred to another city without new data and re-evaluation.

## Reproduce

From the repository root:

```bash
python -m pip install -r requirements.txt
python src/lab3_phase2.py
```

The script prints the split, validation results, final metrics, and the largest test errors. The dataset source is [UCI Bike Sharing](https://archive.ics.uci.edu/dataset/275/bike+sharing+dataset). An external research application of bike-share logs is event detection by Fanaee-T and Gama, [“Event labeling combining ensemble detectors and background knowledge”](https://doi.org/10.1007/s13748-013-0040-3).
