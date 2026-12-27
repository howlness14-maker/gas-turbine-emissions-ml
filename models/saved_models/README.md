# models/saved_models

This folder holds the two final models:

- `final_NOX.joblib`: XGBoost for NOx
- `final_CO.joblib`: Random Forest for CO

Each file is a dictionary with the model, its input features, the target and its settings. Create them from the
project folder with

```bash
python src/data_processing.py   # only if data/processed/gt_processed.csv is missing
python src/train_final.py       # trains both models on 2011-2014 (about 15 seconds)
```

or by running `notebooks/04_final_experiments.ipynb`. The files are up to 16 MB, so they are not stored in the
GitHub repository; the submission zip contains them.
