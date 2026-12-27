"""Load the five yearly files, clean them and create the features.

These are the same steps as in notebooks/01_exploration.ipynb (merge, year column) and
notebooks/02_preprocessing.ipynb (duplicates, new features, log target).

Run from the project folder:  python src/data_processing.py
"""
import os

import numpy as np
import pandas as pd

RAW_FEATURES = ['AT', 'AP', 'AH', 'AFDP', 'GTEP', 'TIT', 'TAT', 'TEY', 'CDP']
PHYSICAL_FEATURES = ['dT', 'CDP_AP', 'air_density']
TEMPORAL_VARS = ['AT', 'AH', 'AFDP', 'TIT', 'TAT', 'TEY']
SEASON_FEATURES = ['season_sin', 'season_cos']


def load_raw(raw_dir='data/raw', years=range(2011, 2016)):
    """Read the yearly CSV files and add a 'year' column (the rows have no timestamps)."""
    frames = []
    for year in years:
        part = pd.read_csv(f'{raw_dir}/gt_{year}.csv')
        part['year'] = year
        frames.append(part)
    return pd.concat(frames, ignore_index=True)


def clean(df):
    """Remove the exact duplicate rows (7 rows in 2014). Missing values: none. Outliers are kept."""
    return df.drop_duplicates().reset_index(drop=True)


def add_features(df):
    """Physical, temporal (inside each year, earlier records only) and season features, and log(1 + CO)."""
    df = df.copy()
    df['dT'] = df['TIT'] - df['TAT']
    df['CDP_AP'] = df['CDP'] / df['AP']
    df['air_density'] = df['AP'] / (df['AT'] + 273.15)

    for col in TEMPORAL_VARS:
        df[col + '_lag1'] = df.groupby('year')[col].shift(1).fillna(df[col])
        df[col + '_roll3'] = df.groupby('year')[col].transform(lambda s: s.rolling(3, min_periods=1).mean())
        df[col + '_roll24'] = df.groupby('year')[col].transform(lambda s: s.rolling(24, min_periods=1).mean())

    # position of a record inside its year (0 = first record), as sin and cos
    position = df.groupby('year').cumcount() / df.groupby('year')['year'].transform('size')
    df['season_sin'] = np.sin(2 * np.pi * position)
    df['season_cos'] = np.cos(2 * np.pi * position)

    if 'CO' in df.columns:
        df['CO_log'] = np.log1p(df['CO'])
    return df


def feature_columns():
    """The 32 input features, in the order of data/processed/gt_processed.csv."""
    return (RAW_FEATURES + PHYSICAL_FEATURES
            + [c + '_lag1' for c in TEMPORAL_VARS]
            + [c + '_roll3' for c in TEMPORAL_VARS]
            + [c + '_roll24' for c in TEMPORAL_VARS]
            + SEASON_FEATURES)


def build_processed(raw_dir='data/raw', out_path='data/processed/gt_processed.csv'):
    """Create the processed file used by notebooks 03 and 04."""
    df = add_features(clean(load_raw(raw_dir)))
    columns = ['year'] + feature_columns() + ['NOX', 'CO', 'CO_log']
    os.makedirs(os.path.dirname(out_path), exist_ok=True)   # the folder may be missing in a fresh copy
    df[columns].to_csv(out_path, index=False)
    return df[columns]


if __name__ == '__main__':
    processed = build_processed()
    print("Saved data/processed/gt_processed.csv:", processed.shape)
