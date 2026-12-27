# data/processed

This folder holds `gt_processed.csv`: the cleaned data (36,726 rows) with the year, the 32 input features,
NOX, CO and CO_log.

Create it from the project folder with

```bash
python src/data_processing.py
```

(about 3 seconds) or by running `notebooks/02_preprocessing.ipynb`. The file is about 16 MB, so it is not stored
in the GitHub repository; the submission zip contains it.
