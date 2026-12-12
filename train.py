"""Train the T1 ensemble and save it as model.zip (track-disjoint validation throughout)."""

# (The docstring above is also the --help description, so the details live here.)
#
#   python -m digit_model.fetch_fonts                            # once: fonts for block N
#   python train.py --output-zip model.zip --cache-dir .cache    # build the shipped model
#   python train.py --k-fold 5 --seed 42 --cache-dir .cache      # evaluate only
#
# The model (see inference.py): four calibrated RBF-SVM members on different feature blocks,
# soft-voted, a 0/1/2 specialist on top, then the digit arbiter for 20 vs 30 km/h.
#
# How one fit works (fit_t1_ensemble):
#   1. 20% of the tracks of each class are held out as calibration tracks.
#   2. Each member's SVM is fitted on the other (fit) tracks plus their augmented copies;
#      its logistic calibrator is fitted on the calibration tracks (never on copies).
#   3. The digit SVM is fitted the same way, and the arbiter on the calibration 20/30 rows.
#   4. Every SVM is refitted on all tracks (+ all copies); the calibrators are kept.
#
# Frames of one physical sign (a "track") are near-duplicates, so every split here is by
# track, and augmented copies always follow their source track (augment.select).
#
# Without --k-fold, one track-disjoint holdout is reported first (skip with --skip-holdout),
# then the final model is fitted on every track and saved. With --k-fold, the pooled
# out-of-fold weighted-F1 is reported (the primary metric); a model is saved only if
# --output-zip is also given. --no-augment reproduces the original, non-augmented T1.

from __future__ import annotations

import argparse
import hashlib
import io
import os
import re
import time
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import NamedTuple

import joblib
import numpy as np
import sklearn
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)
from sklearn.model_selection import StratifiedKFold
from threadpoolctl import threadpool_limits

from augment import Augmented, build_augmented, merge, select
from features import read_image
from inference import (
    MODEL_PATH,
    NEEDED_BLOCKS,
    SPECS,
    DigitSplit,
    Member,
    SoftVote,
    Specialist,
    compact_model,
    group_holdout,
    image_blocks,
    load_model,
    specialist_blend,
)

ROOT = Path(__file__).resolve().parent
AUG_SEEDS = (0, 1)  # two independent full sets of augmented copies
DIGIT_AUG_SEED = 0  # the digit SVM's copies use the first set only
JOBS = {"n": 1}  # members fitted at once (--jobs)


# ---------------------------------------------------------------------------------------
# Data loading and feature caches
# ---------------------------------------------------------------------------------------


def pixel_hash(image):
    """SHA-256 of an image's shape and pixels (cache keys and the model's training record)."""
    return hashlib.sha256(str(image.shape).encode() + image.tobytes()).hexdigest()


def load_dataset(directory):
    """Read `directory/0` ... `directory/4`. File names must be NNNNN_NNNNN_NNNNN.png: the
    middle two fields identify the physical-sign track, which every split groups by.

    Returns (images, labels, paths, track groups, pixel hashes)."""
    directory = Path(directory)
    images, labels, paths, tracks, hashes = [], [], [], [], []
    for label in range(7):
        folder = directory / str(label)
        if not folder.is_dir():
            raise NotADirectoryError(folder)
        files = sorted(p for p in folder.iterdir() if p.is_file() and p.suffix.lower() == ".png")
        if not files:
            raise ValueError(f"Empty class directory: {folder}")
        for path in files:
            match = re.fullmatch(r"(\d{5})_(\d{5})_(\d{5})", path.stem)
            if not match:
                raise ValueError(f"Cannot identify physical-sign track: {path}")
            image = read_image(path)
            images.append(image)
            labels.append(label)
            paths.append(path)
            tracks.append(f"{label}:{match[1]}:{match[2]}")
            hashes.append(pixel_hash(image))
    groups = np.asarray(tracks)
    print(f"Loaded {len(images)} images; class counts {np.bincount(labels).tolist()}; "
          f"{len(set(groups))} groups", flush=True)
    return images, np.asarray(labels), paths, groups, hashes


def slice_blocks(blocks, indices):
    """The rows `indices` of every feature block."""
    return {name: values[indices] for name, values in blocks.items()}


def digest(*parts):
    """Short stable key for cache folders."""
    state = hashlib.sha256()
    for part in parts:
        state.update(part if isinstance(part, bytes) else str(part).encode())
        state.update(b"\0")
    return state.hexdigest()[:12]


def source_bytes(*names):
    """The bytes of source files (relative to the repo root), for cache keys: editing the
    code that produced a cache entry invalidates it."""
    return b"".join((ROOT / name).read_bytes() for name in names)


def cached_arrays(cache_dir, name, key, build):
    """Return `build()` (a dict of arrays), stored as one .npy per entry under
    `cache_dir/name-key/` and reloaded memory-mapped. With no cache_dir, just build."""
    if cache_dir is None:
        return build()
    folder = Path(cache_dir) / f"{name}-{key}"
    if not (folder / "complete.npy").exists():
        arrays = build()
        scratch = folder.with_name(f"{folder.name}.tmp{os.getpid()}")
        scratch.mkdir(parents=True, exist_ok=True)
        for entry, values in arrays.items():
            np.save(scratch / f"{entry}.npy", values)
        np.save(scratch / "complete.npy", np.asarray(sorted(arrays)))
        try:
            scratch.rename(folder)
        except OSError:  # another process finished the same cache first
            for file in scratch.iterdir():
                file.unlink()
            scratch.rmdir()
        print(f"Cached {name} in {folder}", flush=True)
    return {str(entry): np.load(folder / f"{entry}.npy", mmap_mode="r")
            for entry in np.load(folder / "complete.npy")}


def load_copies(cache_dir, name, key, images, labels, groups, needed, seed):
    """Feature blocks `needed` of one set of augmented copies (augment.build_augmented with
    `seed`), cached under `name`. The copies themselves do not depend on `needed`."""

    def build():
        built = build_augmented(images, labels, groups, needed, seed=seed)
        return {**built.blocks, "_labels": built.labels, "_groups": built.groups}

    copies = dict(cached_arrays(cache_dir, name, digest(key, source_bytes("augment.py"), seed),
                                build))
    copy_labels, copy_groups = (np.asarray(copies.pop(k)) for k in ("_labels", "_groups"))
    return Augmented(copies, np.arange(len(copy_labels)), copy_labels, copy_groups)


def load_augmented(cache_dir, images, labels, groups, data_key):
    """Both sets of augmented copies (AUG_SEEDS) with the members' feature blocks."""
    started = time.time()
    augmented = None
    for seed in AUG_SEEDS:
        augmented = merge(augmented, load_copies(cache_dir, "aug", data_key, images, labels,
                                                 groups, NEEDED_BLOCKS, seed))
    print(f"Built {len(augmented.rows)} augmented copies (seeds {list(AUG_SEEDS)}) in "
          f"{time.time() - started:.0f}s", flush=True)
    return augmented


class DigitConfig(NamedTuple):
    """What fit_digit needs: the font templates of block N and an `augment.Augmented` view
    of the block-D copies."""
    templates: dict
    augmented: Augmented


def load_digit(cache_dir, images, labels, groups, hashes, blocks):
    """Add the digit blocks D and N (digit_model/) to `blocks`; return them with the
    DigitConfig for fit_digit. Needs the fonts from `python -m digit_model.fetch_fonts`."""
    import digit_model
    from digit_model.templates import FONT_DIR, FONTS, build_templates

    templates = build_templates(FONT_DIR)
    digit_model.register(templates)
    d_key = digest(source_bytes("digit_model/features.py"), *hashes)
    D = cached_arrays(cache_dir, "orig_D", d_key, lambda: image_blocks(images, ("D",)))["D"]
    n_key = digest(source_bytes("digit_model/features.py", "digit_model/templates.py"),
                   *[(FONT_DIR / name).read_bytes() for name in FONTS], *hashes)
    N = cached_arrays(cache_dir, "orig_N", n_key, lambda: image_blocks(images, ("N",)))["N"]
    copies = load_copies(cache_dir, "aug_D", d_key, images, labels, groups, ("D",),
                         DIGIT_AUG_SEED)
    return {**blocks, "D": D, "N": N}, DigitConfig(templates, copies)


# ---------------------------------------------------------------------------------------
# Fitting
# ---------------------------------------------------------------------------------------


def check_track_disjoint(augmented, held_out_groups, what):
    """Fail if any augmented copy comes from a held-out track (the per-track leak rule)."""
    if augmented is None:
        return
    overlap = set(augmented.groups) & set(held_out_groups)
    print(f"Augmented copies: {len(augmented.rows)} from {len(set(augmented.groups))} tracks; "
          f"overlap with {what} tracks: {len(overlap)}", flush=True)
    if overlap:
        raise AssertionError(f"Augmented copies leak into {what} tracks: {sorted(overlap)[:5]}")


def fit_members(blocks, labels, groups, augmented=None, balanced_calibration=True,
                refit=False):
    """Fit every member of SPECS on one fit/calibration track split (steps 1, 2 and 4 of the
    header comment). Only copies of fit tracks are used before calibration, so calibration
    tracks never see augmented data. Returns ({id: Member}, fit rows, calibration rows)."""
    fit, calibration = group_holdout(labels, groups, fraction=0.2, seed=17)
    extra = select(augmented, set(groups[fit]))
    check_track_disjoint(extra, groups[calibration], "calibration")

    def fit_one(model_id):
        started = time.time()
        member = Member(model_id, balanced_calibration).fit_blocks(
            blocks, labels, fit, calibration, extra, augmented, refit)
        print(f"Fitted {model_id} in {time.time() - started:.1f}s", flush=True)
        return member

    # Members are independent and libsvm releases the GIL while fitting, so threads run the
    # fits in parallel without copying the feature arrays. Results keep SPECS order.
    ids = list(SPECS)
    with ThreadPoolExecutor(max_workers=max(1, min(JOBS["n"], len(ids)))) as pool:
        fitted = list(pool.map(fit_one, ids))
    return dict(zip(ids, fitted)), fit, calibration


def drop_calibration_scores(members):
    """Remove the transient pre-refit calibration scores (they must not be packaged)."""
    for member in members.values():
        member.__dict__.pop("_calibration", None)


def assemble(members):
    """The T1 graph: soft vote of the four base members, then the 0-2 specialist."""
    return Specialist(SoftVote([members[m] for m in list(SPECS)[:4]]), members["SP"], weight=0.3)


def calibration_ensemble(members, rows):
    """The ensemble's probabilities on calibration `rows`, from the members' pre-refit scores
    (their calibrators were fitted on these rows: mildly optimistic, so the arbiter trusts
    the ensemble slightly more than it should). `rows` must be calibration rows of every
    member."""
    per_member = {}
    for model_id, member in members.items():
        cal_rows, scores = member._calibration
        position = {int(row): i for i, row in enumerate(cal_rows)}
        out = np.zeros((len(rows), 7))
        out[:, member.classes_.astype(int)] = member.calibrator.predict_proba(
            scores[[position[int(row)] for row in rows]])
        per_member[model_id] = out
    base = np.mean([per_member[m] for m in list(SPECS)[:4]], axis=0)
    return specialist_blend(base, per_member["SP"], 0.3)


def digit_training_rows(D, labels, groups, rows, augmented):
    """Block-D rows the digit SVM fits on: Training Set `rows`, plus the copies of their
    tracks that are 20 or 30 km/h signs (the hard classes; other copies are left out)."""
    from digit_model.evidence import OTHER, digit_labels

    parts, targets = [D[rows]], [digit_labels(labels[rows])]
    extra = select(augmented, set(groups[rows]))
    if extra is not None:
        keep = extra.labels < OTHER
        parts.append(extra.stacked(("D",), keep)["D"])
        targets.append(digit_labels(extra.labels[keep]))
    return np.concatenate(parts).astype(np.float32), np.concatenate(targets)


def fit_digit(blocks, labels, groups, members, fit, calibration, digit):
    """The digit arbiter on the members' own fit/calibration split (digit_model/evidence.py):
    the digit SVM sees fit tracks (+ copies), the arbiter is fitted on the calibration tracks'
    20/30 rows, then the SVM is refitted on every track in `groups`."""
    from digit_model.evidence import DigitEvidence

    check_track_disjoint(select(digit.augmented, set(groups[fit])), groups[calibration],
                         "digit calibration")
    evidence = DigitEvidence(digit.templates, "arbiter")
    evidence.fit_svm(*digit_training_rows(blocks["D"], labels, groups, fit, digit.augmented))
    cal = calibration[labels[calibration] < 2]
    evidence.fit_share(slice_blocks(blocks, cal), calibration_ensemble(members, cal),
                       labels[cal])
    evidence.fit_svm(*digit_training_rows(blocks["D"], labels, groups, np.arange(len(labels)),
                                          digit.augmented))
    return evidence


def fit_t1_ensemble(blocks, labels, groups, augmented=None, balanced_calibration=True,
                    refit=False, digit=None):
    """Fit the whole model on the rows given (see the header comment). `digit` is a
    DigitConfig, or None for no digit arbiter."""
    members, fit, calibration = fit_members(blocks, labels, groups, augmented,
                                            balanced_calibration, refit)
    evidence = None if digit is None else fit_digit(blocks, labels, groups, members, fit,
                                                     calibration, digit)
    drop_calibration_scores(members)
    model = assemble(members)
    if evidence is not None:
        model = DigitSplit(model, evidence)
    model.fit_groups_ = sorted(set(groups[fit]))
    model.calibration_groups_ = sorted(set(groups[calibration]))
    return model


def restrict(augmented, digit, groups, rows):
    """`augmented` and `digit` limited to copies of the tracks of `rows`."""
    keep = set(groups[rows])
    digit = None if digit is None else digit._replace(augmented=select(digit.augmented, keep))
    return select(augmented, keep), digit


# ---------------------------------------------------------------------------------------
# Evaluation
# ---------------------------------------------------------------------------------------


def evaluate_predictions(predictions, labels, title):
    """Print accuracy, macro/weighted F1, the per-class report and the confusion matrix."""
    metrics = {"accuracy": float(accuracy_score(labels, predictions)),
               "macro_f1": float(f1_score(labels, predictions, labels=np.arange(7),
                                          average="macro", zero_division=0)),
               "weighted_f1": float(f1_score(labels, predictions, average="weighted",
                                             zero_division=0))}
    print(f"\n{title}: {metrics}", flush=True)
    print(classification_report(labels, predictions, labels=np.arange(7), digits=4,
                                zero_division=0))
    print("Confusion matrix (rows=true, columns=predicted):\n",
          confusion_matrix(labels, predictions, labels=np.arange(7)))
    return metrics


def track_folds(labels, groups, k, seed):
    """Yield (fold number, train rows, validation rows); whole tracks stay on one side."""
    unique, first = np.unique(groups, return_index=True)
    group_labels = labels[first]
    if k < 2 or k > np.bincount(group_labels).min():
        raise ValueError("k must be between 2 and the minimum class track count")
    splitter = StratifiedKFold(k, shuffle=True, random_state=seed)
    for fold, (train_groups, valid_groups) in enumerate(splitter.split(unique, group_labels), 1):
        yield (fold, np.flatnonzero(np.isin(groups, unique[train_groups])),
               np.flatnonzero(np.isin(groups, unique[valid_groups])))


def run_k_fold_cv(blocks, labels, groups, k, seed, augmented, balanced, refit, digit):
    """Track-grouped k-fold: fit the whole model on k-1 folds of tracks, predict the held-out
    fold, and report the pooled out-of-fold metrics (the primary metric)."""
    predictions = np.empty(len(labels), dtype=np.int64)
    for fold, train, valid in track_folds(labels, groups, k, seed):
        fold_augmented, fold_digit = restrict(augmented, digit, groups, train)
        check_track_disjoint(fold_augmented, groups[valid], f"fold {fold} validation")
        if fold_digit is not None:
            check_track_disjoint(fold_digit.augmented, groups[valid],
                                 f"fold {fold} digit validation")
        model = fit_t1_ensemble(slice_blocks(blocks, train), labels[train], groups[train],
                                fold_augmented, balanced, refit, fold_digit)
        predictions[valid] = model.predict_blocks(slice_blocks(blocks, valid))
        evaluate_predictions(predictions[valid], labels[valid], f"Track-disjoint fold {fold}")
    return evaluate_predictions(predictions, labels, f"Pooled track-disjoint OOF (seed {seed})")


def report_holdout(blocks, labels, groups, val_split, augmented, balanced, refit, digit):
    """Fit on (1 - val_split) of the tracks and report fit-track and held-out performance."""
    train, valid = group_holdout(labels, groups, val_split)
    holdout_augmented, holdout_digit = restrict(augmented, digit, groups, train)
    check_track_disjoint(holdout_augmented, groups[valid], "holdout validation")
    model = fit_t1_ensemble(slice_blocks(blocks, train), labels[train], groups[train],
                            holdout_augmented, balanced, refit, holdout_digit)
    fit = train[np.isin(groups[train], model.fit_groups_)]
    evaluate_predictions(model.predict_blocks(slice_blocks(blocks, fit)), labels[fit],
                         "Fitting-track performance")
    evaluate_predictions(model.predict_blocks(slice_blocks(blocks, valid)), labels[valid],
                         "Track-disjoint validation")


# ---------------------------------------------------------------------------------------
# Packaging
# ---------------------------------------------------------------------------------------


def package_model(model, output_zip, sv_dtype="float16"):
    """Write model.zip: exactly model.joblib (the payload predict.py loads) and model.sha256.
    The payload layout is part of the grader contract; inference.load_model checks it."""
    compact_model(model, sv_dtype)
    payload = {"format_version": 1, "sklearn_version": sklearn.__version__, "model": model}
    stream = io.BytesIO()
    joblib.dump(payload, stream, compress=3)
    data = stream.getvalue()
    output_zip = Path(output_zip)
    output_zip.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(output_zip, "w", compression=zipfile.ZIP_STORED) as archive:
        archive.writestr("model.joblib", data)
        archive.writestr("model.sha256", hashlib.sha256(data).hexdigest())
    print(f"Saved {output_zip} ({output_zip.stat().st_size / 1e6:.1f} MB); "
          f"archive SHA256={hashlib.sha256(output_zip.read_bytes()).hexdigest()}")


def fit_and_package(blocks, labels, groups, hashes, augmented, balanced, refit, digit, args):
    """Fit the final model on every track, save it, and check it reloads to the same output."""
    model = fit_t1_ensemble(blocks, labels, groups, augmented, balanced, refit, digit)
    model.training_hashes_ = sorted(set(hashes))
    if args.show_train_error:
        evaluate_predictions(model.predict_blocks(blocks), labels,
                             "All development data (includes calibration; NOT a test)")
    output_zip = args.output_zip or MODEL_PATH
    package_model(model, output_zip, args.sv_dtype)
    restored = load_model(output_zip)
    sample = slice_blocks(blocks, np.arange(min(64, len(labels))))
    np.testing.assert_allclose(model.predict_proba_blocks(sample),
                               restored.predict_proba_blocks(sample), atol=1e-12, rtol=0)


# ---------------------------------------------------------------------------------------
# Command line
# ---------------------------------------------------------------------------------------


def build_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=ROOT / "Training Set")
    parser.add_argument("--output-zip", type=Path, default=None,
                        help=f"Where to save the model (default {MODEL_PATH.name}; with "
                             "--k-fold the final fit is skipped unless this is given)")
    parser.add_argument("--cache-dir", type=Path, default=None,
                        help="Reuse feature blocks between runs (e.g. .cache)")
    parser.add_argument("--k-fold", nargs="?", const=5, type=int, default=0,
                        help="Track-grouped k-fold evaluation (default k: 5)")
    parser.add_argument("--seed", type=int, default=42, help="Track-fold seed for --k-fold")
    parser.add_argument("--val-split", type=float, default=0.2,
                        help="Track fraction of the holdout report (without --k-fold)")
    parser.add_argument("--skip-holdout", action="store_true",
                        help="Without --k-fold: skip the holdout report, only fit and save")
    parser.add_argument("--no-augment", action="store_true",
                        help="The original T1: no augmented copies, no refit after "
                             "calibration, no digit arbiter")
    parser.add_argument("--sv-dtype", choices=("float16", "float32"), default="float16",
                        help="Support-vector storage in model.zip (default float16: about "
                             "half the size; float32 is lossless)")
    parser.add_argument("--jobs", type=int, default=min(5, os.cpu_count() or 1),
                        help="Members fitted at once, in threads (default: CPU count, max 5). "
                             "Same model for any value; memory grows with it")
    parser.add_argument("--svm-cache-mb", type=int, default=None,
                        help="libsvm kernel cache per fit in MB (speed only; default 128)")
    parser.add_argument("--eval", "--train-error", dest="show_train_error",
                        action="store_true",
                        help="Also print the final model's error on all training data")
    parser.add_argument("--prepare-only", action="store_true",
                        help="Build the --cache-dir feature caches and exit")
    return parser


def main(argv=None):
    parser = build_parser()
    args = parser.parse_args(argv)
    if not 0 < args.val_split < 0.5:
        parser.error("--val-split must be greater than zero and less than 0.5")
    if args.k_fold != 0 and args.k_fold < 2:
        parser.error("--k-fold must be at least 2")
    JOBS["n"] = max(1, args.jobs)
    if args.svm_cache_mb is not None:
        Member.CACHE_MB = args.svm_cache_mb
    augment = not args.no_augment
    refit = balanced = augment  # --no-augment: holdout calibration, unbalanced calibrators

    with threadpool_limits(limits=1):
        images, labels, _, groups, hashes = load_dataset(args.data_dir)
        data_key = digest(source_bytes("features.py"), NEEDED_BLOCKS, *hashes)
        blocks = cached_arrays(args.cache_dir, "orig", data_key,
                               lambda: image_blocks(images, NEEDED_BLOCKS))
        augmented = digit = None
        if augment:
            augmented = load_augmented(args.cache_dir, images, labels, groups, data_key)
            blocks, digit = load_digit(args.cache_dir, images, labels, groups, hashes, blocks)
        if args.prepare_only:
            print("Feature caches are ready (--prepare-only)", flush=True)
            return 0
        images = None  # free the decoded images; only feature blocks are needed now

        if args.k_fold:
            run_k_fold_cv(blocks, labels, groups, args.k_fold, args.seed, augmented, balanced,
                          refit, digit)
            if args.output_zip is None:
                print("K-fold only: skipping the final fit (pass --output-zip to save a model)",
                      flush=True)
                return 0
        elif not args.skip_holdout:
            report_holdout(blocks, labels, groups, args.val_split, augmented, balanced, refit,
                           digit)
        fit_and_package(blocks, labels, groups, hashes, augmented, balanced, refit, digit, args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
