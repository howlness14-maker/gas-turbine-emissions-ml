"""Train the final models on 2011-2014 and save them to models/saved_models.

Same settings as notebooks/04_final_experiments.ipynb. Run from the project folder:
    python src/train_final.py
"""
import os
import joblib
import pandas as pd

from data_processing import RAW_FEATURES, feature_columns
from models import FINAL_MODELS, make_model

FEATURE_SETS = {'raw9': RAW_FEATURES, 'all32': feature_columns()}


def main(processed_path='data/processed/gt_processed.csv', out_dir='models/saved_models'):
    df = pd.read_csv(processed_path)
    dev = df[df['year'] <= 2014]          # 2015 stays unseen
    os.makedirs(out_dir, exist_ok=True)
    for target, cfg in FINAL_MODELS.items():
        features = FEATURE_SETS[cfg['features']]
        model = make_model(cfg['model'], cfg['log'], cfg['params'])
        model.fit(dev[features], dev[target])
        path = f'{out_dir}/final_{target}.joblib'
        joblib.dump({'model': model, 'features': features, 'target': target, 'settings': cfg}, path)
        print(f"{target}: {cfg['model']} trained on {len(dev)} records -> {path}")


if __name__ == '__main__':
    main()
