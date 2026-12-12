"""The T1 ensemble, track-disjoint splitting, model loading and prediction.

T1 is a soft vote of four calibrated RBF-SVM members (M0, M1, M4, M2), each on its own feature
blocks (SPECS), followed by a specialist (SP) that re-splits the 20 km/h / 30 km/h /
no-passing probability mass. The shipped model wraps it in `DigitSplit`, which re-splits the
20 / 30 mass once more with digit evidence (digit_model/).

Prediction path (predict.py -> run_prediction): list the images -> load_model -> for each
batch, extract the feature blocks (features.py) -> ensemble probabilities -> argmax -> CSV.

model.zip pickles instances of the classes below (and of
`digit_model.evidence.DigitEvidence`), so their names, module and stored attributes must not
change without retraining.
"""

from __future__ import annotations

import csv
import hashlib
import io
import logging
import math
import re
import zipfile
from pathlib import Path

import joblib
import numpy as np
import sklearn
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.utils.multiclass import _ovr_decision_function
from threadpoolctl import threadpool_limits

from features import extract_blocks, read_image, stack

MODEL_PATH = Path(__file__).resolve().parent / "model.zip"
VALID_CLASSES = np.arange(7)
# Class given to an image that cannot be decoded: the most frequent training class
# (1 = 2220 of 6960 images), so one bad file costs one row instead of the whole CSV.
FALLBACK_CLASS = 1
logger = logging.getLogger(__name__)
# Member id -> the feature blocks it is fitted on (features.BLOCKS), in stacking order.
SPECS = {"M0": ("C", "A", "B"), "M1": ("C", "A", "B", "L"),
         "M4": ("C", "A", "B", "U"), "M2": ("H", "A", "B"),
         "SP": ("A", "B", "L")}
NEEDED_BLOCKS = tuple(dict.fromkeys(
    n for names in SPECS.values() for n in names))


def group_holdout(y, groups, fraction=0.2, seed=42):
    """Hold out whole tracks within each class; never split correlated frames."""
    y, groups = np.asarray(y), np.asarray(groups)
    if y.ndim != 1 or groups.shape != y.shape or not 0 < fraction < 1:
        raise ValueError("Invalid labels, groups or holdout fraction")
    for group in np.unique(groups):
        if len(np.unique(y[groups == group])) != 1:
            raise ValueError(f"Mixed labels within track {group}")
    rng = np.random.default_rng(seed)
    held = []
    for label in np.unique(y):
        tracks = np.unique(groups[y == label])
        if len(tracks) < 2:
            raise ValueError(
                f"Class {label} needs at least two independent tracks")
        count = min(len(tracks) - 1, math.ceil(len(tracks) * fraction))
        held.extend(rng.permutation(tracks)[:count])
    mask = np.isin(groups, held)
    train, valid = np.flatnonzero(~mask), np.flatnonzero(mask)
    if set(groups[train]) & set(groups[valid]):
        raise ValueError("Overlapping tracks")
    return train, valid


class MemorySafeScaler(StandardScaler):  # pickled in model.zip
    """Accumulate scaling statistics without full-size float64 temporaries."""

    def fit(self, X, y=None, sample_weight=None):
        self._reset()
        for start in range(0, len(X), 512):
            weights = None if sample_weight is None else sample_weight[start:start + 512]
            self.partial_fit(X[start:start + 512], sample_weight=weights)
        return self


def image_blocks(images, needed=NEEDED_BLOCKS):
    """Feature blocks `needed` for a list of BGR images: {name: (n_images, dim) array}."""
    names = tuple(needed)
    rows = [extract_blocks(image, names) for image in images]
    if not rows:
        raise ValueError("At least one image is required")
    return {name: np.stack([row[name] for row in rows]) for name in names}


def svm_decision_function(pipeline, X, chunk=256):
    """`pipeline.decision_function(X)` for a fitted [transforms ->] multiclass RBF SVC with
    decision_function_shape="ovr", computed with matrix products instead of libsvm's per-pair
    kernel loop: same values to ~1e-7, about 7x faster single-threaded. Prediction only;
    training keeps libsvm's scores for the calibrators."""
    svc = pipeline[-1]
    if (not isinstance(svc, SVC) or svc.kernel != "rbf" or len(svc.classes_) < 3
            or svc.decision_function_shape != "ovr"):
        return pipeline.decision_function(X)
    # Support vectors may be stored as float32 (see compact_model); compute in float64.
    sv = svc.support_vectors_.astype(np.float64, copy=False)
    coef, intercept, gamma = svc.dual_coef_, svc.intercept_, svc._gamma
    sv_norms = (sv * sv).sum(axis=1)
    starts = np.concatenate([[0], np.cumsum(svc.n_support_)])
    n_classes = len(svc.classes_)
    out = []
    for start in range(0, len(X), chunk):
        Z = pipeline[:-1].transform(np.array(X[start:start + chunk], copy=True))
        distances = (Z * Z).sum(axis=1)[:, None] - 2 * Z @ sv.T + sv_norms[None, :]
        K = np.exp(-gamma * np.maximum(distances, 0))
        pairs, p = [], 0
        for i in range(n_classes):  # libsvm's one-vs-one layout of dual_coef_
            for j in range(i + 1, n_classes):
                si, sj = slice(starts[i], starts[i + 1]), slice(starts[j], starts[j + 1])
                pairs.append(K[:, si] @ coef[j - 1, si] + K[:, sj] @ coef[i, sj] + intercept[p])
                p += 1
        pairs = np.stack(pairs, axis=1)
        out.append(_ovr_decision_function(pairs < 0, -pairs, n_classes))
    return np.concatenate(out)


class Member:
    """One calibrated ensemble member: scale -> PCA -> RBF SVM on its SPECS blocks, then a
    logistic calibrator from SVM scores to class probabilities. SP is fitted on classes 0-2
    only."""

    COMPONENTS, C = 256, 10  # PCA size and SVM regularisation shared by all members
    CACHE_MB = 128  # libsvm kernel cache while fitting: speed only, never changes the solution

    def __init__(self, model_id, balanced_calibration=False):
        self.model_id = model_id
        self.blocks = SPECS[model_id]
        self.needed_blocks = set(self.blocks)
        self.balanced_calibration = balanced_calibration

    def _fit_estimator(self, X, y, indices, extra):
        """Scale -> PCA -> RBF SVM on rows `indices` plus the augmented copies in `extra`."""
        training, training_labels = X[indices], y[indices]
        if extra is not None:
            keep = extra.labels < 3 if self.model_id == "SP" else None
            extra_labels = extra.labels if keep is None else extra.labels[keep]
            # Slice only this member's blocks (and SP's classes) before stacking.
            training = np.concatenate([training, stack(extra.stacked(self.blocks, keep),
                                                       self.blocks)])
            training_labels = np.concatenate([training_labels, extra_labels])
        components = min(self.COMPONENTS, len(training) - 1, training.shape[1])
        if components < 1:
            raise ValueError("Insufficient training samples for PCA")
        estimator = Pipeline([
            ("scale", MemorySafeScaler(copy=False)),
            ("pca", PCA(components, svd_solver="randomized", random_state=0)),
            ("clf", SVC(C=self.C, kernel="rbf", gamma="scale", probability=False,
                        decision_function_shape="ovr", random_state=42, cache_size=self.CACHE_MB)),
        ])
        return estimator.fit(training, training_labels)

    def fit_blocks(self, blocks, y, fit_indices, calibration_indices, extra=None,
                   refit_extra=None, refit=False):
        """Fit on `fit_indices` (+ optional augmented `extra`, an `augment.Augmented` view of
        copies of fitting rows), calibrate on `calibration_indices`. Augmented rows are never
        used for calibration. With `refit`, the SVM is then fitted again on the fitting and
        calibration rows together (+ `refit_extra`, copies of both), keeping the calibrator, so
        the final classifier has seen every available track."""
        if self.model_id == "SP":
            fit_indices = fit_indices[y[fit_indices] < 3]
            calibration_indices = calibration_indices[y[calibration_indices] < 3]
        X = stack(blocks, self.blocks)
        self.estimator = self._fit_estimator(X, y, fit_indices, extra)
        scores = self.estimator.decision_function(X[calibration_indices])
        self.calibrator = LogisticRegression(
            C=1.0, max_iter=2000,
            class_weight="balanced" if self.balanced_calibration else None)
        self.calibrator.fit(scores, y[calibration_indices])
        self.classes_ = self.calibrator.classes_
        expected = np.arange(3 if self.model_id == "SP" else 7)
        if not np.array_equal(self.classes_, expected):
            raise ValueError("Missing classes in calibration data")
        # Pre-refit scores of the calibration rows: train.py feeds them to the digit arbiter,
        # then drops them before packaging.
        self._calibration = (calibration_indices, scores)
        if refit:
            everything = np.sort(np.concatenate([fit_indices, calibration_indices]))
            self.estimator = self._fit_estimator(X, y, everything, refit_extra)
        return self

    def predict_proba_blocks(self, blocks):
        """Calibrated probabilities as (n, 5) columns 0-4 (SP leaves 3 and 4 at zero)."""
        X = stack(blocks, self.blocks)
        if hasattr(self, "calibrator"):
            probabilities = self.calibrator.predict_proba(
                svm_decision_function(self.estimator, X))
        else:
            probabilities = self.estimator.predict_proba(X)
        result = np.zeros((len(X), 7), dtype=np.float64)
        result[:, self.classes_.astype(int)] = probabilities
        return result


class SoftVote:
    """Average of the members' probabilities. Also the base class of the other ensemble
    nodes, which supply the `predict_*` methods predict.py uses."""

    def __init__(self, members, weights=None):
        self.members, self.weights = members, weights
        self.needed_blocks = set().union(*(member.needed_blocks for member in members))
        self.classes_ = VALID_CLASSES.copy()

    def predict_proba_blocks(self, blocks):
        return np.average([m.predict_proba_blocks(blocks) for m in self.members],
                          axis=0, weights=self.weights)

    def predict_blocks(self, blocks):
        return self.predict_proba_blocks(blocks).argmax(axis=1)

    def predict_proba_images(self, images):
        return self.predict_proba_blocks(image_blocks(images, sorted(self.needed_blocks)))

    def predict_images(self, images):
        return self.predict_proba_images(images).argmax(axis=1)


def specialist_blend(base, specialist, weight, classes=3):
    """Where the base predicts one of the first `classes` labels, re-split that probability
    mass between them using the specialist. Returns a new array."""
    probabilities = np.array(base, dtype=np.float64)
    selected = probabilities.argmax(axis=1) < classes
    mass = probabilities[selected, :classes].sum(axis=1, keepdims=True)
    probabilities[selected, :classes] = mass * (
        (1 - weight) * probabilities[selected, :classes] / np.maximum(mass, 1e-15)
        + weight * np.asarray(specialist)[selected, :classes])
    return probabilities


class Specialist(SoftVote):
    """`base` probabilities, with the 0/1/2 mass re-split by the SP member (weight 0.3)."""

    def __init__(self, base, specialist, weight=0.3):
        self.base, self.specialist, self.weight = base, specialist, weight
        super().__init__([base, specialist])

    def predict_proba_blocks(self, blocks):
        return specialist_blend(self.base.predict_proba_blocks(blocks),
                                self.specialist.predict_proba_blocks(blocks), self.weight)


class DigitSplit(SoftVote):
    """Where `model` predicts 20 or 30 km/h, re-split that probability mass using the digit
    evidence (digit_model/evidence.py). "split" mode blends the evidence's P(20 | 20 or 30) in
    with weight `weight`; "arbiter" mode replaces the split with it (the arbiter already sees
    the model's own 20-vs-30 log-odds)."""

    def __init__(self, model, evidence, weight=0.3):
        self.model, self.evidence, self.weight = model, evidence, weight
        self.members = [model]
        self.needed_blocks = set(model.needed_blocks) | set(evidence.blocks)
        self.classes_ = VALID_CLASSES.copy()

    def predict_proba_blocks(self, blocks):
        probabilities = self.model.predict_proba_blocks(blocks)
        share = self.evidence.share(blocks, probabilities)
        split = np.zeros_like(probabilities)
        split[:, 0], split[:, 1] = share, 1 - share
        weight = 1.0 if self.evidence.mode == "arbiter" else self.weight
        return specialist_blend(probabilities, split, weight, classes=2)

    def predict_proba_images(self, images):
        self.evidence.register()  # blocks D and N must be known before extraction
        return super().predict_proba_images(images)


def fitted_svcs(model):
    """Every RBF SVC of a T1 model (members, and the digit SVM if present)."""
    ensemble = model.model if isinstance(model, DigitSplit) else model
    pipelines = [m.estimator for m in (*ensemble.base.members, ensemble.specialist)]
    if isinstance(model, DigitSplit):
        pipelines.append(model.evidence.estimator)
    return [p[-1] for p in pipelines]


SV_DTYPES = {"float32": np.float32, "float16": np.float16}


def compact_model(model, dtype="float32"):
    """Store support vectors as float32 (lossless: libsvm's values are float32-exact; about 12%
    smaller model.zip) or float16 (lossy rounding; roughly halves them). Prediction goes through
    svm_decision_function, which converts them back to float64, so libsvm's own
    decision_function (which needs float64) must not be used on a compacted model."""
    for svc in fitted_svcs(model):
        if svc.kernel != "rbf" or svc.decision_function_shape != "ovr" or len(svc.classes_) < 3:
            raise ValueError("compact_model needs multiclass RBF SVCs (svm_decision_function)")
        svc.support_vectors_ = np.ascontiguousarray(svc.support_vectors_, dtype=SV_DTYPES[dtype])
    return model


def load_model(model_path=MODEL_PATH):
    """Load model.zip and check it: exactly model.joblib + model.sha256, a matching hash,
    format_version 1, the same scikit-learn version it was built with (the fast SVM path
    above relies on sklearn internals), and the expected ensemble structure.
    Load trusted files only: the hash detects damage, not attackers."""
    with zipfile.ZipFile(model_path) as archive:
        if sorted(archive.namelist()) != ["model.joblib", "model.sha256"]:
            raise ValueError("Expected model.joblib and model.sha256")
        data = archive.read("model.joblib")
        digest = archive.read("model.sha256").decode("ascii").strip()
    if not re.fullmatch(r"[0-9a-f]{64}", digest) or hashlib.sha256(data).hexdigest() != digest:
        raise ValueError("Model payload checksum mismatch")
    payload = joblib.load(io.BytesIO(data))
    if payload.get("format_version") != 1 or payload.get("sklearn_version") != sklearn.__version__:
        raise ValueError(
            "Unsupported artifact or scikit-learn version; retrain locally")
    model = payload["model"]
    ensemble = model.model if isinstance(model, DigitSplit) else model
    if isinstance(model, DigitSplit) and (
            model.evidence.mode not in ("split", "arbiter") or model.weight != 0.3
            or not hasattr(model.evidence, "share_model")):
        raise ValueError("Unexpected digit evidence")
    if (not isinstance(ensemble, Specialist) or ensemble.weight != 0.3
            or [m.model_id for m in ensemble.base.members] != list(SPECS)[:4]
            or ensemble.specialist.model_id != "SP"):
        raise ValueError("Unexpected T1 ensemble")
    if any(svc.support_vectors_.dtype not in (np.float16, np.float32, np.float64)
           for svc in fitted_svcs(model)):
        raise ValueError("Unexpected support vector dtype")
    return model


def list_input_images(input_dir):
    """Files directly inside `input_dir` whose names end in ".png", sorted by name. The grader
    contract (brief 5.5/5.6) wants exactly one CSV row per such file and every other file
    ignored, so other image extensions are skipped too."""
    input_dir = Path(input_dir)
    if not input_dir.is_dir():
        raise NotADirectoryError(input_dir)
    return sorted(p for p in input_dir.iterdir()
                  if p.is_file() and p.name.endswith(".png"))


def validate_predictions(predictions, count):
    """Check there are `count` integer labels, all in 0-4."""
    values = np.asarray(predictions)
    if (values.shape != (count,) or not np.issubdtype(values.dtype, np.integer)
            or not np.isin(values, VALID_CLASSES).all()):
        raise ValueError("Expected integer class labels 0 through 6")
    return values.astype(np.int64, copy=False)


def predict_files(model, files, batch_size=64):
    """Class label per file, in batches. An unreadable file is logged and gets FALLBACK_CLASS
    instead of stopping the run."""
    if batch_size < 1:
        raise ValueError("batch_size must be positive")
    labels = np.empty(len(files), dtype=np.int64)
    with threadpool_limits(limits=1):
        for start in range(0, len(files), batch_size):
            batch = files[start:start + batch_size]
            images, readable = [], []
            for index, path in enumerate(batch):
                try:
                    images.append(read_image(path))
                    readable.append(index)
                except Exception as error:  # any decode failure (cv2.error, OSError, ...)
                    logger.warning("%s: %s; predicting class %d",
                                   Path(path).name, error, FALLBACK_CLASS)
            batch_labels = np.full(len(batch), FALLBACK_CLASS, dtype=np.int64)
            if images:
                try:
                    batch_labels[readable] = validate_predictions(
                        model.predict_images(images), len(images))
                except Exception:  # one odd image (e.g. 1x1) must not sink the whole batch
                    for index, image in zip(readable, images):
                        try:
                            batch_labels[index] = validate_predictions(
                                model.predict_images([image]), 1)[0]
                        except Exception as error:
                            logger.warning("%s: %s; predicting class %d",
                                           Path(batch[index]).name, error, FALLBACK_CLASS)
            labels[start:start + len(batch)] = batch_labels
    return labels


def write_predictions(output_csv, files, labels):
    """The grader CSV: header `file_name,class`, then one row per file (name as on disk)."""
    labels = validate_predictions(labels, len(files))
    output_csv = Path(output_csv)
    output_csv.parent.mkdir(parents=True, exist_ok=True)
    with output_csv.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(["file_name", "class"])
        writer.writerows((path.name, int(label))
                         for path, label in zip(files, labels))


def run_prediction(input_dir, output_csv):
    """predict.py's whole job: predict every image in `input_dir` into `output_csv`.
    Returns the number of images."""
    files = list_input_images(input_dir)
    labels = predict_files(
        load_model(), files) if files else np.empty(0, dtype=np.int64)
    write_predictions(output_csv, files, labels)
    return len(files)
