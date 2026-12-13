"""
make_extra_apple_photos.py
--------------------------
Turns a public orchard apple dataset into candidate extra training photos
(run once).

The source is "A Multi-Stage, Pixel-Level Annotated Apple Dataset for
Precision Agriculture Research" by Dandan Wang and Bo Wang, Mendeley Data V4,
DOI 10.17632/gfcmdbvw65.4, licensed CC BY 4.0. Its photos show apples on the
tree, each outlined by hand and labelled immature, semi-mature or mature.

The script cuts single whole apples out along their outlines onto white, as the
current photos are. It makes a first guess at each apple's ripeness stage and
writes the candidates to new_apple_photos/<stage>/ for a person to check. Each
stage folder also gets _current_photos.jpg, a sheet of the photos the model
already has for that stage. The person drags wrong guesses to the right
folder and bad photos to reject/. The accepted photos are then moved by hand to
"Apple Ripeness Extra Photos/<stage>/".

Usage (the dataset is downloaded data, so run Python with -I):
    python -I "Model Training/make_extra_apple_photos.py" <dataset-20260508 folder>
"""

from __future__ import annotations

import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

import cv2
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
OUTPUT_DIR = REPO_ROOT / "new_apple_photos"
CURRENT_DATASET = REPO_ROOT / "Apple Ripeness Levels Image Dataset"
SPLITS = ("train", "val", "test")  # the *_resize folders hold the same photos enlarged

MIN_SIZE = 80  # px: the apple's longest side in the orchard photo
MIN_SOLIDITY = 0.95  # outline area / its convex hull: a leaf or apple in front lowers it
MIN_ROUNDNESS = 0.65  # outline area / its enclosing circle: a half-hidden apple lowers it
EDGE = 2  # px: an apple closer than this to the photo's edge is cut off
FILL = 0.92  # the apple's longest side as a share of the square cut-out
NEIGHBOUR_GAP = 3  # photos numbered this close together may show the same apple
# Whole photos this alike (5 of 8x8 = 64 bits) are one photo saved twice, or the next frame.
PHOTO_COPY_SIZE, PHOTO_COPY_BITS = 8, 5
CANDIDATES = {"40%": 70, "60%": 60, "80%": 60, "100%": 25}
FOLDERS = ("20%", "40%", "60%", "80%", "100%", "reject")
SHEET_TILE, SHEET_COLUMNS = 110, 10
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png"}


def is_augmented_copy(stem: str) -> bool:
    """The set also ships photos brightened or with noise added; those are copies."""
    return re.search(r"_(brightness|noise)$", stem) is not None


def apple_outlines(entry: dict) -> list[tuple[str, np.ndarray]]:
    """(label, N x 2 int32 points) for each labelled outline of at least 3 points."""
    outlines = []
    for region in entry.get("regions", []):
        label = region.get("region_attributes", {}).get("name")
        shape = region.get("shape_attributes", {})
        corners = list(zip(shape.get("all_points_x", []), shape.get("all_points_y", [])))
        if label and len(corners) >= 3:
            outlines.append((label, np.array(corners, dtype=float).round().astype(np.int32)))
    return outlines


def usable_outline(points: np.ndarray, width: int, height: int) -> bool:
    """True for a whole apple: big enough, clear of the photo's edge, and not partly hidden."""
    x, y, w, h = cv2.boundingRect(points)
    if max(w, h) < MIN_SIZE:
        return False
    if x < EDGE or y < EDGE or x + w > width - EDGE or y + h > height - EDGE:
        return False
    area = cv2.contourArea(points)
    hull = cv2.contourArea(cv2.convexHull(points))
    _, radius = cv2.minEnclosingCircle(points)
    return hull > 0 and area / hull >= MIN_SOLIDITY and area / (np.pi * radius**2) >= MIN_ROUNDNESS


def cut_out(image: np.ndarray, points: np.ndarray) -> np.ndarray:
    """The apple on white, centred in a square, its longest side FILL of the square's side."""
    x, y, w, h = cv2.boundingRect(points)
    mask = np.zeros((h, w), np.uint8)
    cv2.fillPoly(mask, [(points - [x, y]).astype(np.int32)], 255)
    side = int(round(max(w, h) / FILL))
    canvas = np.full((side, side, 3), 255, np.uint8)
    top, left = (side - h) // 2, (side - w) // 2
    inside = mask > 0
    canvas[top:top + h, left:left + w][inside] = image[y:y + h, x:x + w][inside]
    return canvas


def redness(cut: np.ndarray) -> float:
    """Mean Lab a* over the apple (the pixels that are not white): below 0 green, above red."""
    apple = cut.min(axis=2) < 245
    if not apple.any():
        return 0.0
    return float(cv2.cvtColor(cut, cv2.COLOR_BGR2LAB)[:, :, 1][apple].astype(float).mean() - 128)


def _photo_numbers(stem: str) -> set[tuple[str, int]]:
    """The (series, number) pairs a photo may have been taken as.

    Camera photos are IMG_ and four digits, numbered frames have at most three;
    copies were saved with digits added (IMG_12740 is IMG_1274, 1020 is frame 102).
    A frame ending in 0 may also be a shorter frame with a 0 added (130 or 13).
    Any other name is a series of its own.
    """
    match = re.fullmatch(r"(IMG_)?(\d+)", stem)
    if not match:
        return {(stem, 0)}
    if match.group(1):
        return {("IMG_", int(match.group(2)[:4]))}
    number = int(match.group(2)[:3])
    numbers = {("", number)}
    while number and number % 10 == 0:
        number //= 10
        numbers.add(("", number))
    return numbers


def pick_apples(
    apples: list[tuple[int, str, str]], copy_group: dict[str, int], caps: dict[str, int]
) -> list[int]:
    """Indices of the apples to keep, largest first, at most caps[stage] per stage.

    apples holds (size, photo stem, stage) per usable apple. One apple per photo,
    and none from a photo numbered within NEIGHBOUR_GAP of a kept one, since
    neighbouring photos often show the same apple. A photo saved again under
    another number (same copy_group id) counts as all its numbers.
    """
    members: dict[int, list[str]] = defaultdict(list)
    for stem, group in copy_group.items():
        members[group].append(stem)

    def numbers(stem: str) -> set[tuple[str, int]]:
        stems = members[copy_group[stem]] if stem in copy_group else [stem]
        return set().union(*(_photo_numbers(s) for s in stems))

    kept, taken, blocked = [], Counter(), set()
    for i in sorted(range(len(apples)), key=lambda i: (-apples[i][0], apples[i][1])):
        _, stem, stage = apples[i]
        mine = numbers(stem)
        if taken[stage] < caps.get(stage, 0) and not mine & blocked:
            kept.append(i)
            taken[stage] += 1
            blocked |= {(series, n + d) for series, n in mine for d in range(-NEIGHBOUR_GAP, NEIGHBOUR_GAP + 1)}
    return kept


def first_sort(label: str, a_star: float) -> str:
    """A first guess at the stage: the orchard label narrows it, redness picks within it."""
    if label == "immature apple":
        return "40%"
    if label == "semi-mature apple":
        return "40%" if a_star < -5 else "80%" if a_star >= 12 else "60%"
    if label == "mature apple":
        return "100%" if a_star >= 30 else "80%"
    raise ValueError(f"unknown orchard label: {label!r}")


def read_image(path: Path, flags: int = cv2.IMREAD_COLOR) -> np.ndarray | None:
    return cv2.imdecode(np.frombuffer(path.read_bytes(), np.uint8), flags)


def write_jpeg(path: Path, image: np.ndarray) -> None:
    ok, encoded = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, 95])
    if not ok:
        raise OSError(f"could not encode {path.name}")
    path.write_bytes(encoded.tobytes())


def _trainer():
    """The training script, for its near-copy grouping; imported late so the functions above load without it."""
    here = str(Path(__file__).resolve().parent)
    if here not in sys.path:
        sys.path.insert(0, here)
    import train_final_model
    return train_final_model


def current_photos_sheet(stage: str) -> np.ndarray:
    """One tile per distinct photo the model already has for this stage (copies shown once)."""
    trainer = _trainer()
    paths = sorted(p for p in (CURRENT_DATASET / stage).iterdir() if p.suffix.lower() in IMAGE_EXTENSIONS)
    keep = trainer.first_file_per_group(paths, trainer.near_copy_groups(paths), np.zeros(len(paths)))
    tiles = [
        cv2.resize(image, (SHEET_TILE, SHEET_TILE), interpolation=cv2.INTER_AREA)
        for path, kept in zip(paths, keep)
        if kept and (image := read_image(path)) is not None
    ]
    blank = np.full((SHEET_TILE, SHEET_TILE, 3), 255, np.uint8)
    tiles += [blank] * (-len(tiles) % SHEET_COLUMNS)
    return np.vstack([np.hstack(tiles[i:i + SHEET_COLUMNS]) for i in range(0, len(tiles), SHEET_COLUMNS)])


def main() -> None:
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    dataset = Path(sys.argv[1]).resolve()
    if OUTPUT_DIR.exists():
        sys.exit(f"{OUTPUT_DIR} already exists. Move it away first, so no checked photos are mixed up.")

    photos = []
    for split in SPLITS:
        annotations = json.loads((dataset / f"{split}.json").read_text(encoding="utf-8"))
        photos += [(split, entry) for entry in annotations.values()
                   if not is_augmented_copy(Path(entry["filename"]).stem)]
    # Neighbouring photos, and photos saved twice under other numbers, often show the same apples.
    stems = [Path(entry["filename"]).stem for _, entry in photos]
    copies = _trainer().near_copy_groups(
        [dataset / split / entry["filename"] for split, entry in photos],
        max_bits=PHOTO_COPY_BITS, size=PHOTO_COPY_SIZE,
    )

    apples = []  # (size, photo stem, stage, cut-out) per usable apple
    for (split, entry), stem in zip(photos, stems):
        outlines = apple_outlines(entry)
        image = read_image(dataset / split / entry["filename"]) if outlines else None
        if image is None:
            continue
        for label, points in outlines:
            if usable_outline(points, image.shape[1], image.shape[0]):
                cut = cut_out(image, points)
                apples.append((max(cv2.boundingRect(points)[2:]), stem, first_sort(label, redness(cut)), cut))
    chosen = pick_apples([apple[:3] for apple in apples], dict(zip(stems, copies)), CANDIDATES)
    print(f"{len(photos)} photos (copies skipped), {len(apples)} usable apples, {len(chosen)} chosen")

    for folder in FOLDERS:
        (OUTPUT_DIR / folder).mkdir(parents=True)
    for i in chosen:
        _, stem, stage, cut = apples[i]
        write_jpeg(OUTPUT_DIR / stage / f"orchard_{stem}.jpg", cut)
    for stage in CANDIDATES:
        print(f"  {stage}: {sum(apples[i][2] == stage for i in chosen)} candidates "
              f"(of {sum(apple[2] == stage for apple in apples)} usable apples)")
    for stage in FOLDERS[:-1]:
        write_jpeg(OUTPUT_DIR / stage / "_current_photos.jpg", current_photos_sheet(stage))
    print(f"Wrote {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
