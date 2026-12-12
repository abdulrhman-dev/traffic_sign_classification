"""Check a predictions CSV the way the grader will read it (standard library only).

Usage: python check_predictions.py <images_dir> <predictions.csv> [expected.csv]
"""

import csv
import sys
from pathlib import Path


def main(images_dir, predictions_csv, expected_csv=None):
    images = sorted(p.name for p in Path(images_dir).iterdir() if p.is_file())
    with open(predictions_csv, newline="", encoding="utf-8") as stream:
        rows = list(csv.reader(stream))

    errors = []
    if not rows or rows[0] != ["file_name", "class"]:
        errors.append(f"header must be file_name,class, got {rows[:1]}")
    body = rows[1:]
    predicted = {}
    for row in body:
        if len(row) != 2:
            errors.append(f"bad row {row}")
            continue
        name, label = row
        if label not in {"0", "1", "2", "3", "4", "5", "6"}:
            errors.append(f"{name}: class {label!r} is not an integer 0-6")
        predicted[name] = label
    missing = sorted(set(images) - set(predicted))
    extra = sorted(set(predicted) - set(images))
    if missing:
        errors.append(f"{len(missing)} images have no prediction, e.g. {missing[:3]}")
    if extra:
        errors.append(f"{len(extra)} rows name files not in the folder, e.g. {extra[:3]}")
    if len(body) != len(predicted):
        errors.append("duplicate file_name rows")

    if errors:
        print("FAIL")
        for error in errors:
            print("  -", error)
        return 1
    print(f"PASS: {len(images)} images, {len(body)} predictions, format OK")

    if expected_csv:
        with open(expected_csv, newline="", encoding="utf-8") as stream:
            expected = {r["file_name"]: r["class"] for r in csv.DictReader(stream)}
        scored = [n for n in expected if n in predicted]
        correct = sum(predicted[n] == expected[n] for n in scored)
        print(f"Accuracy on samples: {correct}/{len(scored)}")
        for name in scored:
            if predicted[name] != expected[name]:
                print(f"  wrong: {name} predicted {predicted[name]}, expected {expected[name]}")
    return 0


if __name__ == "__main__":
    if len(sys.argv) not in (3, 4):
        sys.exit(__doc__)
    sys.exit(main(*sys.argv[1:]))
