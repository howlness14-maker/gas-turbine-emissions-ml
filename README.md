# Predicting Gas Turbine NOx and CO Emissions from Operational Sensor Data

ENG345 Machine Learning – Term Project · Team **ML Takımı** · Gebze Technical University

| Member | Student ID | Main responsibility |
|---|---|---|
| Ramazan Pişkin | 220107007039 | Data exploration (`01_exploration.ipynb`) |
| Hüseyin Can Şahin | 230107007004 | Preprocessing and feature engineering (`02_preprocessing.ipynb`) |
| Cihan Taşdemir | 230102002058 | Initial models (`03_modeling.ipynb`) |
| All members | | Final experiments (`04_final_experiments.ipynb`), scripts, report, presentation |

## Project description

A **predictive emission monitoring system (PEMS)**: regression models that estimate the hourly NOx and CO concentrations
(mg/m³) of a natural-gas turbine from nine sensors the plant already measures (ambient temperature, pressure and humidity,
air filter pressure difference, exhaust pressure, turbine inlet and after temperatures, compressor discharge pressure and
energy yield). The models learn from 2011–2014 and are tested once on the unseen year 2015. All validation is done by year,
never with random splits, because the data change over time (drift).

**Main results (test year 2015):**

| Target | Final model | RMSE | MAE | R² | Linear Regression RMSE |
|---|---|---|---|---|---|
| CO | Random Forest | 1.589 | 1.033 | 0.494 | 1.838 |
| NOx | XGBoost | 10.874 | 8.980 | 0.046 | 9.584 |
| NOx | XGBoost + recalibration (first 10% of 2015)* | 8.172 | 6.539 | 0.418 | – |

\* measured on the remaining 90% of 2015. NOx is about 9 mg/m³ lower from 2014 on, and the sensor values do not explain
this drop; correcting the mean error with a few weeks of analyzer readings at the start of the year removes most of it.
Details: `notebooks/04_final_experiments.ipynb` and `reports/final_report.pdf`.

## Data

*Gas Turbine CO and NOx Emission Data Set*, UCI Machine Learning Repository (CC BY 4.0),
https://archive.ics.uci.edu/dataset/551, doi: 10.24432/C5WC95. Introduced by H. Kaya, P. Tüfekci and E. Uzun,
“Predicting CO and NOx emissions from gas turbines: novel data and a benchmark PEMS,” *Turkish Journal of Electrical
Engineering & Computer Sciences*, 27(6), 2019. The five yearly files are in `data/raw/` (36,733 hourly records,
9 inputs, 2 targets). `data/processed/gt_processed.csv` is created by `02_preprocessing.ipynb` or by
`python src/data_processing.py`.

**Generated files.** `data/processed/gt_processed.csv` (16 MB) and the two models in `models/saved_models/`
(up to 16 MB) are too large for GitHub's web upload, so the GitHub repository does not contain them; the
submission zip does. On a fresh copy from GitHub, create them in about 20 seconds:

```bash
python src/data_processing.py   # data/raw -> data/processed/gt_processed.csv
python src/train_final.py       # -> models/saved_models/final_NOX.joblib and final_CO.joblib
```

**Data dictionary**

| Column | Description | Unit |
|---|---|---|
| AT | Ambient temperature | °C |
| AP | Ambient pressure | mbar |
| AH | Ambient humidity | % |
| AFDP | Air filter difference pressure | mbar |
| GTEP | Gas turbine exhaust pressure | mbar |
| TIT | Turbine inlet temperature | °C |
| TAT | Turbine after temperature | °C |
| TEY | Turbine energy yield | MWh |
| CDP | Compressor discharge pressure | mbar |
| CO | Carbon monoxide (target) | mg/m³ |
| NOX | Nitrogen oxides (target) | mg/m³ |

## Repository structure

```
├── README.md
├── requirements.txt
├── data/
│   ├── raw/                      five yearly CSV files from UCI
│   └── processed/                gt_processed.csv, cleaned data with 32 features (generated)
├── notebooks/
│   ├── 01_exploration.ipynb      data quality, statistics, figures 1-4
│   ├── 02_preprocessing.ipynb    duplicates, new features, log(1 + CO)
│   ├── 03_modeling.ipynb         first models with year-based validation
│   └── 04_final_experiments.ipynb  tuning, drift analysis, final test on 2015, feature importance
├── src/
│   ├── data_processing.py        load, clean, create features
│   ├── models.py                 models, settings grids, year folds, final settings
│   ├── evaluation.py             metrics and recalibration
│   ├── train_final.py            train and save the final models
│   └── demo.py                   live demo on 2015
├── models/saved_models/          final_NOX.joblib, final_CO.joblib (generated)
├── reports/
│   ├── figures/                  all figures
│   ├── tables/                   all result tables (CSV)
│   ├── final_report.pdf          final report (IEEE format)
│   ├── progress_report.pdf
│   └── proposal.pdf
└── presentations/
    └── GroupMLTakimi_Presentation.pptx   final presentation slides
```

## Setup

Tested with Python 3.13.

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate      macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
```

## How to run

Run everything from the project folder.

1. **Notebooks** (in this order): `01_exploration` → `02_preprocessing` → `03_modeling` → `04_final_experiments`.
   `02_preprocessing` writes the processed file that notebooks 03 and 04 read.
   Start Jupyter with `jupyter notebook` and use *Kernel → Restart Kernel and Run All Cells*.
   `04_final_experiments` takes about 10 minutes on a laptop.
2. **Scripts** (same results as the notebooks):
   ```bash
   python src/data_processing.py   # data/raw -> data/processed/gt_processed.csv
   python src/train_final.py       # trains the final models on 2011-2014 -> models/saved_models
   python src/demo.py --hours 336  # predicts 2015 and plots two weeks of predictions vs. measurements
   ```

All random seeds are fixed (`random_state=42`), so the notebooks and scripts give the same numbers as the report.

## Methods in short

- **Validation:** three expanding-window folds (2011 → 2012, 2011–2012 → 2013, 2011–2013 → 2014); 2015 is used once.
- **Models:** mean predictor, Linear Regression, Ridge, Decision Tree, Random Forest, XGBoost; for CO also a
  `log(1 + CO)` target. Hyperparameters tuned with `GridSearchCV` on the year folds.
- **Metrics:** RMSE (main), MAE, R², and the mean error (bias) to measure drift.
- **Libraries:** pandas, NumPy, matplotlib, seaborn, scikit-learn, XGBoost.
