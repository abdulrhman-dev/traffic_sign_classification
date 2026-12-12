"""Grader entry point: python predict.py --input-dir DIR --output-csv FILE.

Writes a `file_name,class` CSV with one row (label 0-6) per image in DIR, sorted by file name.
An unreadable image is logged as a WARNING and predicted as class 1; a missing DIR or a
model.zip that fails its checks exits with status 1 and an "ERROR: ..." message.
"""

from __future__ import annotations

import argparse
import logging
import os
import sys
from pathlib import Path

# Keep offline prediction from creating __pycache__ in the submission repository.
sys.dont_write_bytecode = True

# Set thread limits before importing NumPy, OpenCV, or scikit-learn.
for variable in (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
):
    os.environ[variable] = "1"


def main(argv: list[str] | None = None) -> int:
    """Parse the unchanged template interface and write deterministic predictions."""
    parser = argparse.ArgumentParser(
        description="Traffic-sign images -> predictions.csv"
    )
    parser.add_argument(
        "--input-dir", required=True, type=Path, help="Folder containing test PNGs"
    )
    parser.add_argument(
        "--output-csv", required=True, type=Path, help="CSV path (file_name,class)"
    )
    arguments = parser.parse_args(argv)
    logging.basicConfig(level=logging.WARNING, format="WARNING: %(message)s")

    # Imported lazily: --help stays fast, and numpy/cv2/sklearn load after the limits above.
    from inference import run_prediction

    try:
        count = run_prediction(arguments.input_dir, arguments.output_csv)
    except (OSError, ValueError) as error:
        parser.exit(1, f"ERROR: {error}\n")
    print(f"Wrote {count} predictions to {arguments.output_csv}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
