"""Run Task 3 from the project root or directly from PyCharm."""

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
TASK3_DIR = Path(__file__).resolve().parent

# Support direct execution (script directory) and imports from the project root.
if str(TASK3_DIR) not in sys.path:
    sys.path.insert(0, str(TASK3_DIR))
if str(ROOT) not in sys.path:
    sys.path.append(str(ROOT))

import comparator
import data
import visualization


RESULTS = ROOT / "results" / "task3"


def main(final_test=False):
    # Reuse the shared preprocessing; it only runs when a file is missing.
    data.ensure_processed()
    for name in data.PROCESSED_FILES.values():
        path = data.OUT / name
        if not path.exists():
            raise FileNotFoundError(f"Missing processed file: {path}")

    hourly = data.prepare_data()
    print(f"Hourly rows: {len(hourly):,} | "
          f"postal codes: {hourly['postalcode'].nunique()}")

    print("Comparing models with three temporal splits...")
    folds, ranking, test = comparator.compare_models(
        n_splits=3,
        final_test=final_test
    )

    RESULTS.mkdir(parents=True, exist_ok=True)
    folds.to_csv(RESULTS / "validation_folds.csv", index=False)
    ranking.to_csv(RESULTS / "model_comparison.csv")

    visualization.plot_model_comparison(ranking.reset_index())
    visualization.plot_validation_folds(folds)

    if final_test:
        test.to_csv(RESULTS / "test_predictions.csv", index=False)
        visualization.plot_forecast(test)
        visualization.plot_error_by_horizon(test)

    print("Results:", RESULTS)
    print("Plots:", visualization.PLOTS)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--final",
        action="store_true",
        help="Include the final test"
    )
    args = parser.parse_args()
    main(final_test=args.final)
