"""Entry point for the three tasks of the electricity consumption project."""

import argparse
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
os.chdir(ROOT)
sys.path.insert(0, str(ROOT / "source" / "task3"))
sys.path.append(str(ROOT))

from preparaci_i_neteja_de_dades import build_and_save_datasets


CORE_FILES = (
    "consumption_clean.parquet",
    "weather.parquet",
    "socioeconomic.parquet",
    "cadaster_agg.parquet",
)


def ensure_preprocessing():
    """Build the shared datasets once; reuse them on later runs."""
    processed = ROOT / "data" / "processed"
    if not all((processed / name).exists() for name in CORE_FILES):
        build_and_save_datasets()


def run_task1():
    import tasca_1_clustering_de_corbes_di_ries as task1

    task1.main()


def run_task2():
    import classification as task2

    # Task 2 consumes the daily clusters produced by Task 1.
    if not (ROOT / "data" / "processed" / "clustering_results.parquet").exists():
        run_task1()

    task2.main()
    task2.run_models()
    task2.run_comparison()
    task2.run_analysis()
    task2.run_interpret()


def run_task3(final_test=False):
    import task3

    task3.main(final_test=final_test)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--task",
        choices=["1", "2", "3", "all"],
        default="all",
        help="Task to run (default: all)"
    )
    parser.add_argument(
        "--final",
        action="store_true",
        help="Include the final test when running Task 3"
    )
    args = parser.parse_args()

    ensure_preprocessing()

    if args.task in ("1", "all"):
        run_task1()
    if args.task in ("2", "all"):
        run_task2()
    if args.task in ("3", "all"):
        run_task3(final_test=args.final)


if __name__ == "__main__":
    main()
