# Lab 3 — Phase 1: Dataset and Problem Brief

## 1. Dataset and Source

* **Name:** Bike Sharing Dataset (`hour.csv`)
* **Direct link:** [https://archive.ics.uci.edu/ml/datasets/bike+sharing+dataset](https://archive.ics.uci.edu/ml/datasets/bike+sharing+dataset)
* **Where we found it:** UCI Machine Learning Repository (`archive.ics.uci.edu`).
* **Approximate size:** **17,379 rows** (hourly records across 2011 and 2012) and **17 columns** in `hour.csv`.

## 2. What This Data Represents

The dataset captures hourly rental logs from the *Capital Bikeshare* public bike-sharing system in Washington, D.C. (USA) during 2011 and 2012, merged with hourly weather data (from *Freemeteo*) and calendar/holiday indicators. Each row represents a specific operating hour and summarizes how many casual (`casual`), registered (`registered`), and total (`cnt`) users rented a bike during that window. Recording and analyzing this data supports understanding urban shared-mobility demand, planning bike redistribution across stations, and spotting anomalies or city events.

## 3. The Task Framing

* **Target variable:** `cnt` (total number of bikes rented in a given hour).
* **Task type:** **Regression**. Predicting `cnt` means estimating a continuous/numeric quantity of hourly demand from weather and temporal context.
* **Justification and modelling nuance:** Turning this artificially into classification (for example, predicting "low," "medium," or "high" demand using arbitrary thresholds) would throw away valuable information about the actual magnitude of supply–demand imbalance. Keeping it as regression directly estimates how many bikes are needed per hour, treating `cnt` as a continuous numeric target and evaluating error in units of bikes.

## 4. The Features

In `hour.csv`, the **17 original columns** are typed as follows:

| Column | Type | Brief description |
| --- | --- | --- |
| `instant` | Numeric | Sequential record index |
| `dteday` | Date | Date of the record (`YYYY-MM-DD`) |
| `season` | Categorical | Encoded season (1: spring*, 2: summer, 3: fall, 4: winter) |
| `yr` | Categorical | Encoded year (0: 2011, 1: 2012) |
| `mnth` | Categorical | Month of the year (1 to 12) |
| `hr` | Categorical | Hour of the day (0 to 23; cyclical/discrete time slot) |
| `holiday` | Categorical | Binary holiday indicator (0/1) |
| `weekday` | Categorical | Day of the week (0 to 6) |
| `workingday` | Categorical | Binary working-day indicator (1 if neither weekend nor holiday; 0 otherwise) |
| `weathersit` | Categorical | Weather category (1: clear/few clouds up to 4: heavy rain/snow/fog) |
| `temp` | Numeric | Normalized temperature |
| `atemp` | Numeric | Normalized feels-like temperature |
| `hum` | Numeric | Normalized relative humidity |
| `windspeed` | Numeric | Normalized wind speed |
| `casual` | Numeric | Count of casual users |
| `registered` | Numeric | Count of registered users |
| `cnt` | Numeric | Total bike rentals (`casual + registered`, **target**) |

**In the original dataset documentation, code `1` is labeled "springer" (spring).*

## 5. What Research Says Can Be Done With It

In the introductory paper for the dataset, **Hadi Fanaee-T and João Gama** (*"Event labeling combining ensemble detectors and background knowledge"*, *Progress in Artificial Intelligence*, 2013) show that bike-sharing systems act like an urban sensor network: rental patterns reflect both everyday routines and extraordinary events or severe weather in the city (such as storms or Hurricane Sandy in Washington, D.C.). Building on this, such data is used in practice to forecast hourly demand, optimize fleet rebalancing, and detect operational anomalies.

## 6. Your Training Plan

* **Columns to drop (and why):**
* `casual` and `registered`: they sum directly to `cnt` (`casual + registered = cnt`), so keeping them would cause **data leakage** (a trivial shortcut).
* `instant`: a sequential row ID with no genuine predictive signal.
* `dteday`: its calendar information is already broken out into `yr`, `mnth`, and `weekday` (and can be used for chronological ordering or deriving features rather than kept as a raw date string).
* `atemp`: typically strongly collinear with `temp`, so omitting it in the baseline helps avoid redundancy and noise.


* **Raw columns to keep:** `season`, `yr`, `mnth`, `hr`, `holiday`, `weekday`, `workingday`, `weathersit`, `temp`, `hum`, and `windspeed` (with appropriate categorical encoding, e.g., *one-hot encoding* for nominal/discrete variables like `weathersit`, `season`, and `hr`).
* **New features to engineer:**
* `is_rush_hour`: a binary flag for commute rush hours (for example, 7:00–9:00 and 17:00–19:00), especially informative on working days (`workingday == 1`).
* Cyclical encoding of `hr` (using sine and cosine, $\sin(2\pi \cdot \text{hr}/24)$ and $\cos(2\pi \cdot \text{hr}/24)$) to capture continuity between 23:00 and 00:00 without imposing an artificial linear jump.



## 7. Your Proposed Method

For the baseline, we propose **Linear Regression (and/or Ridge Regression)** from the classical toolkit. It is an honest, sensible starting point because the dataset is tabular and moderately sized (~17k rows) with clear numeric and categorical features, making it easy to inspect how factors like temperature, rain, rush hour, or working days relate to demand before moving on to more complex nonlinear models.

## 8. Your Evaluation Metric

We choose **MAE (Mean Absolute Error)**—with **RMSE** alongside it as a secondary reference—rather than accuracy (which does not apply to regression) or $R^2$ alone. **MAE** measures average error directly in **bikes per hour**, which maps cleanly to operational cost: underpredicting demand means empty docks and missed rides, while overpredicting means unnecessary repositioning or idle bikes where they are not needed.

## 9. One Honest Limitation

Because the data covers only Washington, D.C. in 2011–2012, this model can mislead anyone who applies it to another city, a system with different station density, or modern mobility habits (such as e-bikes, scooters, or remote work) without recalibrating it.

---

Would you like to move on to **Phase 2** (Python notebook/script outline, train/test split or cross-validation, baseline model, metrics, error analysis, and post-error limitation), or tweak anything in this Phase 1 draft first?
