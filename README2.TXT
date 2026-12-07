# Lab 3 — Phase 1: Dataset and Problem Brief

**Submission deadline:** 10 December 2026  
**Dataset:** UCI Bike Sharing Dataset, hourly file (`hour.csv`)  
**Question:** Can calendar and weather information predict the number of bike rentals in an hour?

## 1. Dataset and source

The UCI Bike Sharing Dataset contains 17,379 hourly records and 17 columns. We use `hour.csv`, covering 2011–2012. The data came from the Capital Bikeshare system in Washington, D.C.; the dataset authors aggregated its rental logs by hour and added weather information from Freemeteo and calendar indicators. The source and dataset files are in the [UCI Machine Learning Repository](https://archive.ics.uci.edu/dataset/275/bike+sharing+dataset) and in this repository's `data/bike+sharing+dataset/` folder.

## 2. What the data represents

Each row describes one operating hour: the date and time, weather and calendar context, and counts of casual, registered, and total rentals. The logs are records of a real public bike-sharing service, not a survey or simulated sample. The data can help describe how demand changes with time and weather.

## 3. Task framing

- **Target:** `cnt`, the total number of rentals during an hour.
- **Task:** regression. `cnt` is a non-negative integer count; we model its numeric magnitude and report error in rentals per hour. Binning demand into arbitrary classes would discard information about the size of the demand.
- **Question:** given the calendar and weather context for an hour, estimate how many bikes will be rented in that hour.

## 4. Original columns and types

| Column | Type | Meaning |
| --- | --- | --- |
| `instant` | Numeric identifier | Sequential row index |
| `dteday` | Date | Date of the observation |
| `season` | Categorical code | Season: 1 winter, 2 spring, 3 summer, 4 fall |
| `yr` | Categorical code | 0 for 2011, 1 for 2012 |
| `mnth` | Categorical code | Month, 1–12 |
| `hr` | Categorical code | Hour of day, 0–23 |
| `holiday` | Binary categorical | Whether the date is a holiday |
| `weekday` | Categorical code | Day of week, 0–6 |
| `workingday` | Binary categorical | Whether the date is neither a weekend nor a holiday |
| `weathersit` | Categorical code | Weather category, from clear/few clouds to heavy precipitation |
| `temp` | Numeric | Normalized temperature |
| `atemp` | Numeric | Normalized feels-like temperature |
| `hum` | Numeric | Normalized humidity |
| `windspeed` | Numeric | Normalized wind speed |
| `casual` | Numeric count | Casual-user rentals |
| `registered` | Numeric count | Registered-user rentals |
| `cnt` | Numeric count | Total rentals; target (`casual + registered`) |

**Season-code check:** the archived `Readme.txt` in the repository says code 1 is “springer,” but this conflicts with the UCI variable table and the January records. We follow UCI's mapping (1 winter, 2 spring, 3 summer, 4 fall) and preserve this discrepancy here so it is not silently carried into the analysis.

## 5. What research has done with these data

Fanaee-T and Gama's paper, “Event labeling combining ensemble detectors and background knowledge,” applies event detection and labeling to a real bike-sharing usage log. The authors combine detector outputs with external background information to identify unusual events in the series; their case study includes the demand disruption around Hurricane Sandy. This is a concrete application of this type of mobility data. Our project asks a different question: predicting hourly rental counts.

**Reference:** Hadi Fanaee-T and João Gama (2014), *Progress in Artificial Intelligence*, 2, 113–127. [Article and DOI](https://doi.org/10.1007/s13748-013-0040-3).

## 6. Training plan

- **Target and leakage:** predict `cnt`. Drop `casual` and `registered` because their sum is the target; using them would reveal the answer. Drop `instant` because it is an identifier.
- **Predictors:** one-hot encode `season`, `yr`, `mnth`, `holiday`, `weekday`, `workingday`, and `weathersit`; use `temp`, `hum`, and `windspeed` as numeric features. Omit `atemp` from the baseline because it overlaps strongly with `temp`.
- **Time features:** use `dteday` only to sort and split chronologically. Derive sine and cosine features from `hr`, plus `is_rush_hour` for hours 7–9 and 17–19. We do not treat hour as a linear number.
- **Missing data:** UCI reports no missing values. The code checks the required input columns and stops if that assumption is false.
- **Split:** preserve whole dates and use the earliest 70% of dates for training, the next 10% for validation, and the final 20% for test. Select Ridge regularization on validation, refit on train plus validation, then evaluate once on the held-out later dates.

## 7. Proposed method

Use Ridge regression as the baseline. It is a regularized linear model that gives an interpretable starting point for structured calendar, weather, and numeric inputs. The code scales features using training data only and clips negative predictions to zero because rental counts cannot be negative.

## 8. Evaluation metric

Use MAE as the primary metric: it reports the typical prediction error directly in rentals per hour. Report RMSE as a secondary metric because it gives more weight to large misses. Underprediction may leave too few bikes available; overprediction may cause unnecessary repositioning.

## 9. One honest limitation

The data covers only Washington, D.C. in 2011–2012 and has no station-level or recent-demand features. The resulting model may not transfer to current usage or another city, and the error analysis should show whether it misses commute peaks.

## Phase 2 files

Run `python src/lab3_phase2.py` from the repository root after installing `requirements.txt`. The held-out metrics and specific error examples are recorded in `reports/phase2_results.md`.
