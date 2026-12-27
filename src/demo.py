"""Live demo: the saved models predict NOx and CO for the unseen year 2015.

Input -> processing -> output:
  1. read the raw 2015 sensor file (data/raw/gt_2015.csv),
  2. clean it and create the features (same code as in training),
  3. predict NOx and CO with the saved final models,
  4. print the errors and plot the predictions against the measurements.

Run from the project folder:  python src/demo.py --hours 336
"""
import argparse
import joblib
import matplotlib.pyplot as plt

from data_processing import load_raw, clean, add_features
from evaluation import scores, recalibrate


def main(hours=336):
    data = add_features(clean(load_raw(years=[2015])))           # steps 1 and 2
    print(f"2015 records: {len(data)}")

    fig, axes = plt.subplots(2, 1, figsize=(12, 7), sharex=True)
    for ax, target, color in zip(axes, ['NOX', 'CO'], ['steelblue', 'indianred']):
        saved = joblib.load(f'models/saved_models/final_{target}.joblib')
        pred = saved['model'].predict(data[saved['features']])        # step 3
        y = data[target].values

        s = scores(y, pred)                                            # step 4
        print(f"{target} ({saved['settings']['model']}): RMSE {s['RMSE']:.3f}, MAE {s['MAE']:.3f}, "
              f"R2 {s['R2']:.3f}, mean error {s['Bias']:+.2f} mg/m3")
        if target == 'NOX':
            bias, y_rest, pred_rest = recalibrate(pred, y)
            r = scores(y_rest, pred_rest)
            print(f"   with recalibration on the first 10% of 2015 (bias {bias:.2f}): "
                  f"RMSE {r['RMSE']:.3f}, R2 {r['R2']:.3f} on the remaining 90%")

        ax.plot(y[:hours], color='black', linewidth=1, label='measured')
        ax.plot(pred[:hours], color=color, linewidth=1, label=f"predicted ({saved['settings']['model']})")
        ax.set_ylabel(f'{target} (mg/m3)')
        ax.set_title(f'{target}: first {hours} records of 2015')
        ax.legend(loc='upper right')
    axes[-1].set_xlabel('Record number in 2015 (about one per hour)')
    plt.tight_layout()
    plt.savefig('reports/figures/demo_2015.png', dpi=150)
    plt.show()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Predict NOx and CO for 2015 with the saved models.')
    parser.add_argument('--hours', type=int, default=336, help='number of records to plot (336 = about two weeks)')
    main(parser.parse_args().hours)
