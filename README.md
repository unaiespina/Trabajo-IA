# Trabajo-IA — Lab 3

Group project for Lab 3: predict hourly bike-rental demand using the UCI Bike Sharing Dataset.

## Project files

- [Phase 1 dataset and problem brief](README2.TXT)
- [Phase 2 baseline code](src/lab3_phase2.py)
- [Phase 2 results and error analysis](reports/phase2_results.md)
- Raw dataset files: `data/bike+sharing+dataset/hour.csv`, `day.csv`, and `Readme.txt`

## Run the baseline

From the repository root, install the Python dependencies and run:

```bash
python -m pip install -r requirements.txt
python src/lab3_phase2.py
```

The script uses a chronological 70%/10%/20% train, validation, and test split by date. It selects the Ridge penalty on validation data, refits on train plus validation, then reports MAE, RMSE, R², and the largest held-out errors.

## Dataset and source

The hourly file has 17,379 rows and 17 columns and covers Capital Bikeshare in Washington, D.C., in 2011–2012. See the [UCI dataset page](https://archive.ics.uci.edu/dataset/275/bike+sharing+dataset). The dataset's introductory study applied event labeling to bike-share demand logs: Fanaee-T and Gama, [“Event labeling combining ensemble detectors and background knowledge”](https://doi.org/10.1007/s13748-013-0040-3).

## Data note

The archived dataset `Readme.txt` describes `season=1) as spring, but the UCI variable table and January rows support the mapping used in this project: 1 winter, 2 spring, 3 summer, 4 fall. The discrepancy and modeling decision are documented in [README2.TXT](README2.TXT).
