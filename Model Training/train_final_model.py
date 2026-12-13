"""
train_final_model.py
---------------------
Trains the FINAL deployable SVM model on 100% of the dataset, using the
hyperparameters already found via GridSearchCV in SVM.py.

Why this is separate from SVM.py:
    SVM.py's job was to EVALUATE the model (train/test split, cross
    validation, hyperparameter search) - it deliberately holds back data
    so it can report honest performance numbers.

    This script's job is different: now that model selection and evaluation
    are done, we retrain on ALL available images (no held-out split) using
    the hyperparameters already chosen, so the final deployed model learns
    from every image you have. This is standard practice once you're done
    comparing/justifying model choice and are ready to ship.

    Before the final fit it prints an honest cross-validated score of a model
    with these settings: copies of one photo (saved again rotated or mirrored)
    count once and stay on one side of every split, and each ripeness stage
    counts the same in the mean.

What the model is trained on:
    By default each training photo is first run through the app's own detector
    (UI/image_pipeline.detect_apples) and the model learns from the crop the
    app would classify. At prediction time the app only ever sees detector
    crops, not whole photos, so training on whole photos teaches features such
    as a stalk or a dried calyx tail that the detector now trims off. If the
    detector finds nothing in a photo, the whole photo is used instead.
    Pass --whole-images to reproduce the older whole-photo training.

Output:
    svm_final_model.pkl (apple) or svm_banana_model.pkl (--fruit banana) - saved via joblib, contains the fitted pipeline
    (scaler + SVM) and the label encoder, ready to be loaded by predict.py.

Requirements:
    pip install opencv-python numpy scikit-learn scikit-image joblib
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import cv2
import numpy as np
import joblib
from skimage.feature import graycomatrix, graycoprops
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.svm import SVC


# ---------------------------------------------------------------------------
# Setup: import the shared preprocessing module (searches upward)
# ---------------------------------------------------------------------------
import importlib


def find_preprocessing_module():
    """
    Locate preprocessing.py by searching upward from this script's location
    (and recursively downward at each level), then import it correctly
    whether it is a standalone file or part of a real package (e.g.
    "module/Module1/" with its own __init__.py, config.py, model.py, etc,
    using relative imports internally like "from .config import ...").

    A plain sys.path.append() + "from preprocessing import ..." only works
    for standalone files - if preprocessing.py belongs to a package, that
    approach breaks its internal relative imports with:
        ImportError: attempted relative import with no known parent package

    This function handles both cases automatically.
    """
    start = Path(__file__).resolve().parent
    preprocessing_path = None
    for parent in [start] + list(start.parents):
        matches = list(parent.rglob("preprocessing.py"))
        if matches:
            preprocessing_path = matches[0]
            break

    if preprocessing_path is None:
        raise FileNotFoundError(
            f"Could not find a 'preprocessing.py' file anywhere above {start}. "
            f"Check your folder structure."
        )

    package_dir = preprocessing_path.parent
    package_name = package_dir.name
    parent_of_package = str(package_dir.parent)

    # Try package-style import FIRST (e.g. "Module1.preprocessing"). This
    # works whether or not Module1 has an __init__.py - Python 3 supports
    # "namespace packages" without one - and is REQUIRED if preprocessing.py
    # uses relative imports internally (e.g. "from .config import ...").
    if parent_of_package not in sys.path:
        sys.path.insert(0, parent_of_package)
    try:
        return importlib.import_module(f"{package_name}.preprocessing")
    except ImportError:
        pass

    # Fall back to flat-file import (old style, no internal relative imports).
    dir_str = str(package_dir)
    if dir_str not in sys.path:
        sys.path.insert(0, dir_str)
    return importlib.import_module("preprocessing")


_preprocessing = find_preprocessing_module()
segment_background = _preprocessing.segment_background
apply_clahe = _preprocessing.apply_clahe


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
OUTPUT_DIR = Path(__file__).resolve().parent
REPO_ROOT = OUTPUT_DIR.parent

# The app's fruit profiles give each fruit's reject label and model file.
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
from module.fruits import get_profile  # noqa: E402

# Relative to the repository so the script runs on any machine. Each
# sub-folder is one ripeness stage, named exactly as the app shows it.
DATASET_DIRS = {
    "apple": REPO_ROOT / "Apple Ripeness Levels Image Dataset",
    "banana": REPO_ROOT / "Banana Ripeness Dataset",
}

# Extra photos for a fruit, in the same stage sub-folders as its dataset: apples
# cut out of public orchard photos by make_extra_apple_photos.py and checked by
# hand (credits in the folder's SOURCES.md). Each one is a different apple.
EXTRA_DIRS = {"apple": REPO_ROOT / "Apple Ripeness Extra Photos"}

# OPTIONAL reject class ("Not Apple", "Not Banana": the fruit profile's
# reject_label). Put photos of things the detector must NOT report as fruit
# (leaves, branches, hands, empty backgrounds) in this folder; every fruit's
# model uses it. It is deliberately kept OUTSIDE the datasets so the six-class
# evaluation scripts (SVM.py, RandomForest.py, CNN.py, compare_model.py) and
# the accuracy figures reported from them are unchanged.
NEGATIVES_DIR = OUTPUT_DIR / "not_apple_images"
MIN_NEGATIVES_WARNING = 60

# Apples shown in banana mode must come out "Not Banana", so the banana model
# also learns from apple photos, cut out as the app cuts an apple. One photo in
# APPLE_NEGATIVE_STEP of each stage is used (the even positions); the tests
# check apples from the other positions (tests/test_classification.py).
APPLE_NEGATIVE_STEP = 2
NOT_APPLE_REJECT_PROBABILITY = 0.5  # same rule the app uses

IMAGE_SIZE = (256, 256)
VALID_EXTENSIONS = {".jpg", ".jpeg", ".png"}
RANDOM_STATE = 42

# Hyperparameters already found via GridSearchCV in SVM.py - fill in your
# actual best params here if different.
SVM_BEST_PARAMS = {"C": 10, "gamma": 0.01, "kernel": "rbf"}


# ---------------------------------------------------------------------------
# Feature extraction (identical to SVM.py - must never drift from this)
# ---------------------------------------------------------------------------
def extract_color_features(image: np.ndarray, bins: int = 32) -> np.ndarray:
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)

    hist_h = cv2.calcHist([hsv], [0], None, [bins], [0, 180])
    hist_s = cv2.calcHist([hsv], [1], None, [bins], [0, 256])
    hist_v = cv2.calcHist([hsv], [2], None, [bins], [0, 256])
    hist = np.concatenate([hist_h, hist_s, hist_v]).flatten()
    hist = hist / (hist.sum() + 1e-7)

    stats = np.array([
        hsv[:, :, 0].mean(), hsv[:, :, 0].std(),
        hsv[:, :, 1].mean(), hsv[:, :, 1].std(),
        hsv[:, :, 2].mean(), hsv[:, :, 2].std(),
    ])

    return np.concatenate([hist, stats])


def extract_texture_features(image: np.ndarray) -> np.ndarray:
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    glcm = graycomatrix(
        gray,
        distances=[1],
        angles=[0, np.pi / 4, np.pi / 2, 3 * np.pi / 4],
        levels=256,
        symmetric=True,
        normed=True,
    )

    return np.array([
        graycoprops(glcm, "contrast").mean(),
        graycoprops(glcm, "dissimilarity").mean(),
        graycoprops(glcm, "homogeneity").mean(),
        graycoprops(glcm, "energy").mean(),
        graycoprops(glcm, "correlation").mean(),
        graycoprops(glcm, "ASM").mean(),
    ])


def extract_features(image: np.ndarray) -> np.ndarray:
    return np.concatenate([extract_color_features(image), extract_texture_features(image)])


def preprocess_image(image: np.ndarray) -> np.ndarray:
    return apply_clahe(segment_background(image))


# ---------------------------------------------------------------------------
# Dataset loading
# ---------------------------------------------------------------------------
def load_image(path: Path) -> np.ndarray | None:
    image = cv2.imread(str(path))
    if image is None:
        return None
    return cv2.resize(image, IMAGE_SIZE)


def detector_crop(path: Path, fruit: str = "apple") -> np.ndarray | None:
    """Return the crop the app would classify for this photo.

    Uses the same detect-and-crop functions as the app, so training crops
    cannot drift from served crops. Returns None when the detector finds no
    fruit (or the file cannot be read). With several detections the largest is
    used; each dataset photo shows one ripeness level.
    """
    # Imported here so --whole-images does not need the app's image pipeline.
    from UI.image_pipeline import crop_detection, decode_image, detect_apples

    try:
        preprocessing, _, apples, _, _ = detect_apples(decode_image(path.read_bytes()), fruit)
    except Exception:
        return None
    if not apples:
        return None

    largest = max(apples, key=lambda apple: apple["bbox"][2] * apple["bbox"][3])
    return crop_detection(preprocessing, largest, fruit)


def banana_mode_crops(path: Path) -> list[np.ndarray]:
    """The crops banana mode cuts from a photo: the photo detector's largest, and the live camera's."""
    from module.Module1.live_camera import ApplePredictionProcessor
    from UI.image_pipeline import decode_image

    crops = []
    still = detector_crop(path, "banana")
    if still is not None:
        crops.append(still)
    try:
        frame = decode_image(path.read_bytes())
    except Exception:
        return crops
    processor = ApplePredictionProcessor(get_profile("banana"))
    return crops + [
        processor._classification_crop(frame, box, rect) for box, rect in processor._detect(frame)
    ]


def crop_features(crop: np.ndarray) -> np.ndarray:
    """Features of a detector crop, computed exactly as module/classification.py does."""
    resized = cv2.resize(crop, IMAGE_SIZE, interpolation=cv2.INTER_AREA)
    return extract_features(preprocess_image(resized))


# ---------------------------------------------------------------------------
# Near-copies: one photo saved again rotated or mirrored
# ---------------------------------------------------------------------------
# Copies must count once and stay on one side of a train/test split, or the
# score mostly tests photos the model has already seen. The fingerprint is
# 16x16 (256 bits): an 8x8 one of fruit on a plain backdrop is mostly the
# backdrop, and at 2 of 64 bits it linked 318 different bananas and 2 apples.
# Past 8 bits, different bananas start to match.
NEAR_COPY_SIZE = 16
NEAR_COPY_BITS = 8
_POPCOUNT = np.array([bin(value).count("1") for value in range(256)], dtype=np.uint8)


def _dihedral_hashes(path: Path, size: int = NEAR_COPY_SIZE) -> np.ndarray | None:
    """The photo's size x size dHash in each of its 8 rotations and mirrors, as packed bytes."""
    try:
        gray = cv2.imdecode(np.frombuffer(path.read_bytes(), np.uint8), cv2.IMREAD_GRAYSCALE)
    except (OSError, cv2.error):
        return None
    if gray is None:
        return None
    hashes = []
    for turns in range(4):
        rotated = np.rot90(gray, turns)
        for variant in (rotated, np.fliplr(rotated)):
            small = cv2.resize(variant, (size + 1, size), interpolation=cv2.INTER_AREA).astype(np.int16)
            hashes.append(np.packbits(small[:, 1:] > small[:, :-1]))
    return np.array(hashes)


def near_copy_groups(sources: list[Path], max_bits: int = NEAR_COPY_BITS,
                     size: int = NEAR_COPY_SIZE) -> np.ndarray:
    """A group id per entry: rotated or mirrored copies within ``max_bits`` of ``size * size`` share one.

    Groups are chained, so a copy of a copy joins too. Repeated paths share an
    id, and a file that cannot be read gets a group of its own.
    """
    files = list(dict.fromkeys(sources))
    hashes = [_dihedral_hashes(path, size) for path in files]
    readable = [i for i, packed in enumerate(hashes) if packed is not None]
    parent = list(range(len(files)))

    def root(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    if readable:
        variants = np.array([hashes[i] for i in readable])  # (photos, 8 variants, bytes)
        for i, upright in enumerate(variants[:, 0, :]):
            differing = _POPCOUNT[upright ^ variants].sum(axis=2).min(axis=1)
            for j in np.nonzero(differing <= max_bits)[0]:
                parent[root(readable[i])] = root(readable[j])
    group_of = {path: root(i) for i, path in enumerate(files)}
    return np.array([group_of[path] for path in sources])


def first_file_per_group(sources: list[Path], groups: np.ndarray, labels: np.ndarray) -> np.ndarray:
    """True for each sample whose source is the first file seen for its (group, label).

    Every crop cut from that file is kept with it. A copy filed under another
    label is kept too, so no label loses its only example.
    """
    first: dict[tuple, Path] = {}
    return np.array([
        first.setdefault((group, label), source) == source
        for source, group, label in zip(sources, groups, labels)
    ], dtype=bool)


def training_groups(sources: list[Path], is_extra: np.ndarray) -> np.ndarray:
    """A group id per sample: near-copy groups for the dataset and reject photos, one per extra photo.

    The extra photos are different apples by construction, and apples cut out
    onto white look alike to the near-copy hash, which would link them to each
    other and to dataset photos.
    """
    groups = np.empty(len(sources), dtype=np.int64)
    base = [source for source, extra in zip(sources, is_extra) if not extra]
    groups[~is_extra] = near_copy_groups(base) if base else []
    offset = int(groups[~is_extra].max()) + 1 if base else 0
    extras = list(dict.fromkeys(source for source, extra in zip(sources, is_extra) if extra))
    extra_group = {source: offset + index for index, source in enumerate(extras)}
    groups[is_extra] = [extra_group[source] for source, extra in zip(sources, is_extra) if extra]
    return groups


def load_dataset(dataset_dir: Path, use_crops: bool = True,
                 fruit: str = "apple") -> tuple[np.ndarray, np.ndarray, list[Path]]:
    """Features, labels and each sample's source file, for the photos in each class folder."""
    if not dataset_dir.exists():
        raise FileNotFoundError(f"Dataset directory not found: {dataset_dir}")

    class_dirs = sorted([d for d in dataset_dir.iterdir() if d.is_dir()])
    print(f"Found {len(class_dirs)} classes: {[d.name for d in class_dirs]}")

    X, y, sources = [], [], []
    for class_dir in class_dirs:
        _load_class_images(class_dir, class_dir.name, X, y, sources, use_crops, fruit)

    return np.array(X), np.array(y), sources


def _load_class_images(class_dir: Path, label: str, X: list, y: list, sources: list,
                       use_crops: bool = True, fruit: str = "apple") -> int:
    """Extract features for every image in ``class_dir`` and append them with ``label``."""
    image_paths = sorted(p for p in class_dir.iterdir() if p.suffix.lower() in VALID_EXTENSIONS)
    return _load_images(image_paths, label, X, y, sources, use_crops, fruit)


def _load_images(image_paths: list[Path], label: str, X: list, y: list, sources: list,
                 use_crops: bool = True, fruit: str = "apple") -> int:
    """Extract features for each image, cut out by ``fruit``'s detector; append them with ``label`` and the path."""
    loaded = cropped = 0
    for img_path in image_paths:
        try:
            crop = detector_crop(img_path, fruit) if use_crops else None
            if crop is not None:
                features = crop_features(crop)
                cropped += 1
            else:
                image = load_image(img_path)
                if image is None:
                    continue
                features = extract_features(preprocess_image(image))
        except Exception:
            continue
        X.append(features)
        y.append(label)
        sources.append(img_path)
        loaded += 1

    detail = f" ({cropped} detector crops, {loaded - cropped} whole photos)" if use_crops else ""
    print(f"  Class '{label}': {loaded}/{len(image_paths)} images{detail}")
    return loaded


def add_negatives(X: np.ndarray, y: np.ndarray, sources: list[Path], reject_label: str = "Not Apple",
                  use_crops: bool = True, fruit: str = "apple") -> tuple[np.ndarray, np.ndarray, list[Path]]:
    """Append the optional reject-class images, if the folder has any."""
    if not NEGATIVES_DIR.exists():
        print(f"No '{reject_label}' folder ({NEGATIVES_DIR.name}) - training ripeness classes only.")
        return X, y, sources

    neg_X, neg_y, neg_sources = [], [], []
    count = _load_class_images(NEGATIVES_DIR, reject_label, neg_X, neg_y, neg_sources, use_crops, fruit)
    if count == 0:
        print(f"'{NEGATIVES_DIR.name}' has no usable images - training ripeness classes only.")
        return X, y, sources

    if count < MIN_NEGATIVES_WARNING:
        print(f"  WARNING: only {count} '{reject_label}' images. "
              f"Aim for roughly 100 (one apple class has ~100) or the class will be unreliable.")

    return np.vstack([X, np.array(neg_X)]), np.concatenate([y, np.array(neg_y)]), sources + neg_sources


def add_apple_negatives(X: np.ndarray, y: np.ndarray, sources: list[Path], reject_label: str,
                        use_crops: bool = True) -> tuple[np.ndarray, np.ndarray, list[Path]]:
    """Append one apple photo in APPLE_NEGATIVE_STEP of each stage with ``reject_label``.

    Each extra crop banana mode cuts from a photo carries that photo's path.
    """
    photos = []
    for stage_dir in sorted(d for d in DATASET_DIRS["apple"].iterdir() if d.is_dir()):
        stage_photos = sorted(p for p in stage_dir.iterdir() if p.suffix.lower() in VALID_EXTENSIONS)
        photos += stage_photos[::APPLE_NEGATIVE_STEP]

    print(f"Apple photos (1 in {APPLE_NEGATIVE_STEP} of each stage) as '{reject_label}':")
    neg_X, neg_y, neg_sources = [], [], []
    _load_images(photos, reject_label, neg_X, neg_y, neg_sources, use_crops, fruit="apple")
    if use_crops:
        # Banana mode boxes a slice or the yellow band of some apples, which a
        # whole-apple crop does not teach the model to reject.
        added = 0
        for path in photos:
            for crop in banana_mode_crops(path):
                try:
                    neg_X.append(crop_features(crop))
                except Exception:
                    continue
                neg_y.append(reject_label)
                neg_sources.append(path)
                added += 1
        print(f"  plus {added} crops banana mode cuts from them (photo and live camera)")
    return np.vstack([X, np.array(neg_X)]), np.concatenate([y, np.array(neg_y)]), sources + neg_sources


def stage_scores(true: np.ndarray, predicted: np.ndarray, stages: tuple[str, ...]) -> dict[str, float]:
    """Accuracy of each stage present in ``true``, their mean, and the mean share at most one stage off.

    Every stage weighs the same in "mean" and "within_one", however many photos
    it has, so a large stage cannot hide a weak one.
    """
    position = {stage: index for index, stage in enumerate(stages)}
    scores: dict[str, float] = {}
    near = []
    for stage in stages:
        is_stage = true == stage
        if is_stage.any():
            scores[stage] = float(np.mean(predicted[is_stage] == stage))
            near.append(np.mean([abs(position.get(guess, np.inf) - position[stage]) <= 1
                                 for guess in predicted[is_stage]]))
    present = [scores[stage] for stage in stages if stage in scores]
    scores["mean"] = float(np.mean(present)) if present else float("nan")
    scores["within_one"] = float(np.mean(near)) if near else float("nan")
    return scores


def report_honest_accuracy(pipeline: Pipeline, X: np.ndarray, y: np.ndarray, groups: np.ndarray,
                           is_extra: np.ndarray, profile, seeds: int = 5) -> dict[str, float]:
    """Print a cross-validated score of a model with these settings, judged by the app's rules.

    The final model is fit on everything, so it cannot be scored on its own
    training data. Here a clone is fit on four fifths and scored on the rest,
    five times; samples of one group (copies of one photo) stay on the same
    side, and each seed shuffles the folds differently. As in the app, the
    stage is the most likely ripeness class, and a photo is rejected when
    P(reject_label) >= NOT_APPLE_REJECT_PROBABILITY. Returns the mean stage
    accuracy of the original and of the extra photos (nan without extras).
    """
    from sklearn.base import clone
    from sklearn.model_selection import StratifiedGroupKFold

    stages, reject_label = tuple(profile.stages), profile.reject_label
    is_fruit = np.isin(y, stages)
    subsets = {"All photos": is_fruit}
    if is_extra.any():
        subsets.update({"Original photos": is_fruit & ~is_extra, "Extra photos": is_fruit & is_extra})

    results = {name: [] for name in subsets}
    caught, wrongly_rejected = [], []
    for seed in range(seeds):
        predicted = np.empty(len(y), dtype=object)
        rejected = np.zeros(len(y), dtype=bool)
        for train, test in StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=seed).split(X, y, groups):
            model = clone(pipeline).fit(X[train], y[train])
            classes = list(model.classes_)
            probabilities = model.predict_proba(X[test])
            stage_columns = [classes.index(stage) for stage in stages if stage in classes]
            best = probabilities[:, stage_columns].argmax(axis=1)
            predicted[test] = [classes[stage_columns[column]] for column in best]
            if reject_label in classes:
                rejected[test] = probabilities[:, classes.index(reject_label)] >= NOT_APPLE_REJECT_PROBABILITY
        for name, mask in subsets.items():
            results[name].append(stage_scores(y[mask], predicted[mask], stages))
        if (~is_fruit).any():
            caught.append(rejected[~is_fruit].mean())
        wrongly_rejected.append(rejected[is_fruit].mean())

    def spread(values: list[float]) -> str:
        return f"{np.mean(values):.1%} ({min(values):.0%}-{max(values):.0%} over {seeds} seeds)"

    print(f"\nHonest check: 5 folds, shuffled {seeds} ways; copies of a photo stay in one fold; "
          f"every stage weighs the same.")
    for name, runs in results.items():
        mask = subsets[name]
        print(f"  {name}:")
        for stage in stages:
            if stage in runs[0]:
                print(f"    {stage:10s} {spread([run[stage] for run in runs])}  ({int((y[mask] == stage).sum())} photos)")
        print(f"    Mean of the stages     {spread([run['mean'] for run in runs])}")
        print(f"    At most one stage off  {spread([run['within_one'] for run in runs])}")
    if caught:
        fruit = reject_label.removeprefix("Not ").lower()
        print(f"  {reject_label} check (the app's rule: reject when P >= {NOT_APPLE_REJECT_PROBABILITY}):")
        print(f"    {reject_label} photos correctly rejected  {spread(caught)}")
        print(f"    Real {fruit}s wrongly rejected        {spread(wrongly_rejected)}")

    def mean_of(name: str) -> float:
        return float(np.mean([run["mean"] for run in results[name]])) if name in results else float("nan")

    return {
        "original_mean": mean_of("Original photos" if is_extra.any() else "All photos"),
        "extra_mean": mean_of("Extra photos"),
    }


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser(description="Train the final deployable SVM.")
    parser.add_argument(
        "--fruit", choices=sorted(DATASET_DIRS), default="apple",
        help="which fruit's model to train (default: apple)",
    )
    parser.add_argument(
        "--whole-images", action="store_true",
        help="train on whole photos instead of the detector's crops (the older behaviour)",
    )
    parser.add_argument(
        "--output", type=Path, default=None,
        help="where to save the model (default: the fruit's model file next to this script)",
    )
    args = parser.parse_args()
    use_crops = not args.whole_images
    profile = get_profile(args.fruit)
    output = args.output or profile.model_path

    source = "detector crops" if use_crops else "whole photos"
    print(f"Loading FULL {args.fruit} dataset as {source} (no train/test split - this is the final model)...")
    X, y, sources = load_dataset(DATASET_DIRS[args.fruit], use_crops, args.fruit)
    is_extra = np.zeros(len(y), dtype=bool)
    extra_dir = EXTRA_DIRS.get(args.fruit)
    if extra_dir is not None and extra_dir.exists():
        print(f"\nLoading the extra photos in '{extra_dir.name}'...")
        extra_X, extra_y, extra_sources = load_dataset(extra_dir, use_crops, args.fruit)
        if len(extra_y):
            X, y, sources = np.vstack([X, extra_X]), np.concatenate([y, extra_y]), sources + extra_sources
            is_extra = np.concatenate([is_extra, np.ones(len(extra_y), dtype=bool)])
    X, y, sources = add_negatives(X, y, sources, profile.reject_label, use_crops, args.fruit)
    if args.fruit == "banana":
        X, y, sources = add_apple_negatives(X, y, sources, profile.reject_label, use_crops)
    is_extra = np.concatenate([is_extra, np.zeros(len(y) - len(is_extra), dtype=bool)])

    # Copies of one photo count once: keep the first file of each group and label.
    groups = training_groups(sources, is_extra)
    keep = first_file_per_group(sources, groups, y)
    print("\nPhotos kept, and copies dropped (the same photo saved again rotated or mirrored):")
    for label in sorted(set(y)):
        kept = {source for source, k, l in zip(sources, keep, y) if k and l == label}
        dropped = {source for source, k, l in zip(sources, keep, y) if not k and l == label}
        print(f"  {label:12s} {len(kept):4d} kept, {len(dropped):4d} dropped")
    X, y, groups, is_extra = X[keep], y[keep], groups[keep], is_extra[keep]
    print(f"\nTotal samples used for final training: {len(X)}")

    pipeline = Pipeline([
        ("scaler", StandardScaler()),
        ("svm", SVC(
            C=SVM_BEST_PARAMS["C"],
            gamma=SVM_BEST_PARAMS["gamma"],
            kernel=SVM_BEST_PARAMS["kernel"],
            probability=True,   # needed so predict.py can return confidence scores
            random_state=RANDOM_STATE,
        )),
    ])

    report_honest_accuracy(pipeline, X, y, groups, is_extra, profile)

    encoder = LabelEncoder()
    y_encoded = encoder.fit_transform(y)
    print("\nTraining final SVM on every photo (copies counted once)...")
    pipeline.fit(X, y_encoded)

    joblib.dump({"model": pipeline, "label_encoder": encoder}, output)
    print(f"\nFinal deployable model saved to: {output}")
    print("This model has seen every image in the dataset and is ready for predict.py.")


if __name__ == "__main__":
    main()