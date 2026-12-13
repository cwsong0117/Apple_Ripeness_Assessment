# Apple Extra Photos Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Add hand-checked orchard apple photos to the apple model's training data, make the training script report the honest score, and retrain the apple model once the user has seen the before and after numbers.

**Architecture:** `Model Training/train_final_model.py` gains near-copy grouping, copy removal, loading of a new `Apple Ripeness Extra Photos/` folder, and one honest report that replaces the two plain 5-fold reports. A one-off script, `Model Training/make_extra_apple_photos.py`, turns the Mendeley orchard set into single-apple cut-outs on white, pre-sorted into `new_apple_photos/<stage>/` for the user to check. The photos the user accepts move into the new folder with a `SOURCES.md`.

**Tech Stack:** Python 3.12, OpenCV, numpy, scikit-learn 1.9.0 SVM, stdlib `unittest`.

**Spec:** `docs/superpowers/specs/2026-12-13-apple-extra-photos-design.md`

## Global Constraints

- Stages, in order: `20%`, `40%`, `60%`, `80%`, `100%`, `Overripe`; reject label `Not Apple`. Read both from `module/fruits.py` (`profile.stages`, `profile.reject_label`); never hard-code them in the trainer.
- The features, the preprocessing and the SVC settings do not change: C=10, gamma=0.01, rbf kernel, probability=True, random_state=42.
- `Apple Ripeness Levels Image Dataset/` is not modified. The banana model file is not modified.
- `Model Training/svm_final_model.pkl` is replaced only after the user has seen the before and after numbers and said yes. Until then, trained models go to the scratch folder, outside the repo.
- Near-copies: a 64-bit dHash (9×8 grayscale, left-right gradient) is taken of each of the 8 rotations and mirrors of a photo. Two photos are copies when any pair is within 2 bits. Groups are chained (single linkage).
- Honest score: StratifiedGroupKFold(n_splits=5, shuffle=True), repeated with random_state 0–4. The stage is the most probable ripeness stage, ignoring the reject class, as `module/classification.py` does. A sample is rejected when P(reject) ≥ 0.5.
- The orchard source: "A Multi-Stage, Pixel-Level Annotated Apple Dataset for Precision Agriculture Research", Dandan Wang and Bo Wang, Mendeley Data V4, DOI 10.17632/gfcmdbvw65.4, CC BY 4.0. It stays outside the repo, unpacked at `C:\Users\cwson\AppData\Local\Temp\claude\s\086527416355\scratchpad\mendeley_data\dataset-20260508`. Anything that reads it runs with `python -I`.
- Work happens on branch `apple-extra-photos`, in a git worktree at `E:\School_Project\Apple_Ripeness_Assessment-extra-photos`, with one commit per task. It is not inside the main checkout, because the trainer's upward `rglob("preprocessing.py")` would find a nested copy. Nothing is pushed. The branch is merged into `main` only with the user's OK. Files keep LF line endings.
- Setup: copy the main checkout's `Banana Ripeness Dataset/` into the worktree. It is git-ignored, and without it the banana tests skip.
- No new dependencies. Run the tests from the worktree root with `python -I -m unittest discover -s tests -v`.
- Measured in a throwaway check before planning (215 orchard apples labelled by the first sort, not yet checked by the user):

  | | Original photos, honest six-stage mean | Orchard apples | Not Apple caught |
  |---|---|---|---|
  | Current recipe | 50.9% | 0% (40%, 60%), 12% (80%), 48% (100%); 56% called Overripe | 97% |
  | With the orchard apples | about 57% | about 84% | 84–90% |

  - Dropping copies changes the score on original photos by less than a point.
  - Overripe and 20% lose some accuracy, while 40% and 80% gain a lot.
  - The fall in Not Apple caught is a known trade-off, to be shown to the user in Task 5.
- Rulings made while planning:
  - **20% starts empty.** The orchard set has no young fruitlets like the 20% photos, so 40% gets 70 candidates and the user may move any young-looking ones to 20%.
  - **At most one apple per run of neighbouring photos, not per photo.** Neighbouring camera photos often show the same apples from another angle.
  - **215 candidates, not about 270.**

## Review Focus

1. **The same photo in two stage folders** (a near-copy group spanning two labels): copy removal keeps one file per label, and the split keeps them on one side. Tested in Task 1.
2. **Banana mode's several crops from one apple photo**: they share one source file, so they are kept or dropped together and stay on one side of the split. Tested in Task 1, and exercised by the banana run in Task 3.
3. **No extra-photos folder** (a fresh clone, or before Task 4): training runs on the original photos only, as before. Exercised by the "before" run in Task 3.
4. **Orchard data quirks**: the unlabelled region, outlines with fewer than 3 points, the `_brightness` and `_noise` copies, and the enlarged `*_resize` folders. Tested in Task 2.
5. **Stray files after the user's check**: a moved reference sheet, or a file that is not a candidate. The keep step moves only `orchard_*.jpg`. Checked by the counts in Task 4.

---

### Task 1: Near-copy groups and copy removal

**Files:**
- Modify: `Model Training/train_final_model.py` (new constant and two functions, after `crop_features`)
- Create: `tests/test_training_groups.py`

**Interfaces:**
- Produces:
  - `NEAR_COPY_BITS = 2`
  - `near_copy_groups(sources: list[Path], max_bits: int = NEAR_COPY_BITS) -> np.ndarray`: one int group id per entry, and repeated paths get the same id. An unreadable file gets a group of its own.
  - `first_file_per_group(sources: list[Path], groups: np.ndarray, labels: np.ndarray) -> np.ndarray`: a bool mask, True for every sample whose source is the first file seen for its (group, label).
- Tests load the trainer with `importlib.util.spec_from_file_location`, because its folder name has a space.

- [ ] **Step 1: Write the failing tests**

```python
def test_rotated_and_mirrored_copies_join_the_original(self):
    # smooth random image (blurred noise, 160x120) saved as PNG, plus its
    # np.rot90 and np.fliplr copies, a different smooth image, and a text file
    groups = TRAIN.near_copy_groups([original, rotated, mirrored, other, original, broken])
    self.assertEqual(len({groups[0], groups[1], groups[2], groups[4]}), 1)
    self.assertNotEqual(groups[3], groups[0])
    self.assertEqual(len(set(groups[[0, 3, 5]])), 3)

def test_keeps_one_file_per_group_and_label_with_all_its_crops(self):
    sources = [a, a, b, c, d]
    mask = TRAIN.first_file_per_group(sources, np.array([0, 0, 0, 1, 0]), np.array(["x", "x", "x", "y", "z"]))
    self.assertEqual(mask.tolist(), [True, True, False, True, True])
```

- [ ] **Step 2: Run them and see them fail**

Run: `python -I -m unittest tests.test_training_groups -v`
Expected: 2 errors, `AttributeError: module 'train_final_model' has no attribute 'near_copy_groups'`.

- [ ] **Step 3: Implement both functions in `Model Training/train_final_model.py`**

Read each distinct file once with `cv2.imdecode(np.frombuffer(path.read_bytes(), np.uint8), cv2.IMREAD_GRAYSCALE)`. Pack the 8 hashes per photo with `np.packbits` and count differing bits with a 256-entry popcount table, not `np.bitwise_count`, because numpy is not pinned. Chain pairs within `max_bits` with union-find.

- [ ] **Step 4: Run the tests and see them pass**

Run: `python -I -m unittest tests.test_training_groups -v`
Expected: 2 tests OK.

- [ ] **Step 5: Commit**

```bash
git add "Model Training/train_final_model.py" tests/test_training_groups.py
git commit -m "Group rotated and mirrored copies of training photos"
```

### Task 2: Orchard cut-outs and the first sort

**Files:**
- Create: `Model Training/make_extra_apple_photos.py`, `tests/test_extra_apple_photos.py`
- Modify: `.gitignore` (add `new_apple_photos/`)

**Interfaces:**
- Consumes: `near_copy_groups`, `first_file_per_group` (Task 1), for the reference sheets.
- Produces (module `make_extra_apple_photos`, loaded by path in tests):
  - `MIN_SIZE = 80`, `MIN_SOLIDITY = 0.95`, `MIN_ROUNDNESS = 0.65`, `FILL = 0.92`, `RUN_GAP = 3`
  - `CANDIDATES = {"40%": 70, "60%": 60, "80%": 60, "100%": 25}`
  - `is_augmented_copy(stem: str) -> bool`: True for names ending `_brightness` or `_noise`.
  - `apple_outlines(entry: dict) -> list[tuple[str, np.ndarray]]`: (label, int32 N×2 points) for each VIA region with a label and at least 3 points.
  - `usable_outline(points: np.ndarray, width: int, height: int) -> bool`: True when the longest side is at least `MIN_SIZE`, the box is 2 px or more from every edge, solidity is at least `MIN_SOLIDITY`, and the outline fills at least `MIN_ROUNDNESS` of its enclosing circle.
  - `cut_out(image: np.ndarray, points: np.ndarray) -> np.ndarray`: a square BGR image, white outside the outline, with the apple's longest side at `FILL` of the square's side, centred.
  - `redness(cut: np.ndarray) -> float`: the mean Lab a* minus 128 over the pixels that are not white.
  - `photo_runs(stems: list[str]) -> dict[str, int]`: a run id per stem. Within one series (`IMG_<n>`, or a plain number), photos whose numbers are within `RUN_GAP` of the previous photo share a run.
  - `first_sort(label: str, a_star: float) -> str`:
    - `immature apple` → `40%`
    - `semi-mature apple` → `40%` if a* < -5, `80%` if a* ≥ 12, else `60%`
    - `mature apple` → `100%` if a* ≥ 30, else `80%`
- Command: `python -I "Model Training/make_extra_apple_photos.py" <dataset-20260508 folder>`. It reads only the `train`, `val` and `test` folders and their JSON, and skips the augmented copies. It takes the largest usable apple in each run, then the largest candidates up to `CANDIDATES` per stage. It writes:
  - `new_apple_photos/<stage>/orchard_<photo stem>.jpg`
  - an empty `new_apple_photos/20%/` and `new_apple_photos/reject/`
  - `_current_photos.jpg` in each stage folder: one tile per distinct current photo of that stage, 110 px, 10 per row

- [ ] **Step 1: Write the failing tests** (synthetic images, no dataset needed)

```python
def test_cut_out_puts_the_apple_on_white_with_a_small_margin(self):
    # green 200x200 image, red disc of radius 40 at the centre, outline from cv2.ellipse2Poly
    cut = PHOTOS.cut_out(image, outline)
    self.assertEqual(cut.shape[0], cut.shape[1])
    self.assertLessEqual(abs(cut.shape[0] - round(81 / PHOTOS.FILL)), 2)
    self.assertEqual(cut[0, 0].tolist(), [255, 255, 255])
    self.assertEqual(cut[cut.shape[0] // 2, cut.shape[1] // 2].tolist(), [0, 0, 255])

def test_usable_outline_keeps_whole_apples_only(self):
    self.assertTrue(PHOTOS.usable_outline(circle((150, 150), 50), 300, 300))
    self.assertFalse(PHOTOS.usable_outline(circle((150, 150), 30), 300, 300))   # too small
    self.assertFalse(PHOTOS.usable_outline(circle((45, 150), 50), 300, 300))    # cut off by the edge
    self.assertFalse(PHOTOS.usable_outline(bitten((150, 150), 50), 300, 300))   # a quarter hidden

def test_photo_runs_link_neighbours_in_one_series_only(self):
    runs = PHOTOS.photo_runs(["IMG_7039", "IMG_7040", "IMG_7041", "IMG_7045", "1170", "1172", "1180", "7040"])
    self.assertEqual(runs["IMG_7039"], runs["IMG_7041"])
    self.assertNotEqual(runs["IMG_7041"], runs["IMG_7045"])
    self.assertEqual(runs["1170"], runs["1172"])
    self.assertNotEqual(runs["1172"], runs["1180"])
    self.assertNotEqual(runs["7040"], runs["IMG_7040"])

def test_first_sort_follows_the_orchard_label_then_redness(self):
    self.assertEqual(PHOTOS.first_sort("immature apple", 5.0), "40%")
    self.assertEqual(
        [PHOTOS.first_sort("semi-mature apple", a) for a in (-6, 0, 12)], ["40%", "60%", "80%"]
    )
    self.assertEqual([PHOTOS.first_sort("mature apple", a) for a in (29, 30)], ["80%", "100%"])

def test_unlabelled_broken_and_augmented_entries_are_skipped(self):
    # entry with 3 regions: labelled (4 points), unlabelled, labelled with 2 points
    self.assertEqual([label for label, _ in PHOTOS.apple_outlines(entry)], ["mature apple"])
    self.assertTrue(PHOTOS.is_augmented_copy("IMG_5407_noise"))
    self.assertFalse(PHOTOS.is_augmented_copy("IMG_5407"))
```

- [ ] **Step 2: Run them and see them fail**

Run: `python -I -m unittest tests.test_extra_apple_photos -v`
Expected: an error, because `make_extra_apple_photos.py` does not exist.

- [ ] **Step 3: Implement `Model Training/make_extra_apple_photos.py`, and add `new_apple_photos/` to `.gitignore`**

- [ ] **Step 4: Run the tests and see them pass**

Run: `python -I -m unittest tests.test_extra_apple_photos -v`
Expected: 5 tests OK.

- [ ] **Step 5: Make the candidates**

Run: `python -I "Model Training/make_extra_apple_photos.py" "C:\Users\cwson\AppData\Local\Temp\claude\s\086527416355\scratchpad\mendeley_data\dataset-20260508"`
Expected:
- The script prints the number of runs with a usable apple (about 550) and the candidates per stage: 40% 70, 60% 60, 80% 60, 100% 25. The 20% and reject folders are empty.
- `git status` does not show `new_apple_photos/`.
- A sheet of each folder, viewed by the builder, shows single whole apples on white.

- [ ] **Step 6: Commit**

```bash
git add "Model Training/make_extra_apple_photos.py" tests/test_extra_apple_photos.py .gitignore
git commit -m "Cut orchard apples out onto white as candidate extra photos"
```

- [ ] **Step 7: Stop. The user checks the photos.**

Give the user the folder path and these instructions:
- Open each stage folder in File Explorer with large icons, next to its `_current_photos.jpg`.
- Drag a wrong photo to the right stage folder. Drag a bad one (hidden, blurred, not one whole apple) to `reject`.
- Say when done.

Tasks 3–5 can run once the user answers. Task 3 does not depend on the check.

### Task 3: Honest scoring and the extra folder in the trainer

**Files:**
- Modify: `Model Training/train_final_model.py` (loaders, `main`; replace `report_stage_accuracy` and `report_not_apple_quality`)
- Modify: `tests/test_training_groups.py`

**Interfaces:**
- Consumes: `near_copy_groups`, `first_file_per_group` (Task 1).
- Produces:
  - `EXTRA_DIRS = {"apple": REPO_ROOT / "Apple Ripeness Extra Photos"}`, with the same stage sub-folders as the dataset.
  - `load_dataset(dataset_dir, use_crops=True, fruit="apple") -> tuple[np.ndarray, np.ndarray, list[Path]]`. The third value is each sample's source file. `_load_class_images` lists files in sorted order.
  - `add_negatives(X, y, sources, reject_label=..., use_crops=True, fruit="apple") -> (X, y, sources)`
  - `add_apple_negatives(X, y, sources, reject_label, use_crops=True) -> (X, y, sources)`: each extra crop banana mode cuts from a photo carries that photo's path.
  - `stage_scores(true: np.ndarray, predicted: np.ndarray, stages: tuple[str, ...]) -> dict[str, float]`. It returns one accuracy per stage present in `true`, plus:
    - `"mean"`: the average of those stage accuracies
    - `"within_one"`: the average over stages of the share predicted at most one stage away
  - `report_honest_accuracy(pipeline, X, y, groups, is_extra, profile, seeds=5) -> dict[str, float]`. `y` holds label strings, and the pipeline is cloned for each fold. It prints:
    - each stage's accuracy and the mean, with the range over seeds
    - the within-one figure
    - the reject check (rejects caught, real fruit wrongly rejected)
    - when `is_extra` has any True, the same stage figures for original and extra photos separately

    It returns `{"original_mean": ..., "extra_mean": ...}`, with `nan` when there are no extra photos.
- `main()` flow:
  1. Load the dataset, then `EXTRA_DIRS[fruit]` if it exists.
  2. Add the negatives, and in banana mode the apple negatives.
  3. Compute `near_copy_groups`.
  4. Drop copies with `first_file_per_group`, printing the files kept and dropped per label.
  5. Run `report_honest_accuracy`.
  6. Encode the labels, fit on everything, and save.

- [ ] **Step 1: Write the failing test**

```python
def test_stage_scores_average_over_stages_and_count_near_misses(self):
    scores = TRAIN.stage_scores(np.array(["A", "A", "B", "C"]), np.array(["A", "B", "B", "A"]), ("A", "B", "C"))
    self.assertAlmostEqual(scores["A"], 0.5)
    self.assertAlmostEqual(scores["B"], 1.0)
    self.assertAlmostEqual(scores["C"], 0.0)
    self.assertAlmostEqual(scores["mean"], 0.5)
    self.assertAlmostEqual(scores["within_one"], 2 / 3)
```

- [ ] **Step 2: Run it and see it fail**

Run: `python -I -m unittest tests.test_training_groups -v`
Expected: 1 error (`stage_scores` missing), 2 OK.

- [ ] **Step 3: Implement the loaders, `stage_scores`, `report_honest_accuracy` and the new `main()` flow; delete the two old report functions**

- [ ] **Step 4: Run the tests and see them pass**

Run: `python -I -m unittest tests.test_training_groups -v`
Expected: 3 tests OK.

- [ ] **Step 5: The "before" run** (no extra folder exists yet)

Run (in the background, with the output kept as `train_before.log` in the scratch folder): `python -I -u "Model Training/train_final_model.py" --output <scratch>/svm_before.pkl`
Expected:
- About 187 distinct apple photos are kept: 20% 14, 40% 11, 60% 14, 80% 13, 100% 37, and Overripe the rest.
- The six-stage mean is about 50% (46–54% over the seeds), and the Not Apple check catches about 94%.
- No traceback.

- [ ] **Step 6: The banana run** (checks the shared code; the banana model file is not touched)

Run (in the background): `python -I -u "Model Training/train_final_model.py" --fruit banana --output <scratch>/banana_check.pkl`
Expected: the honest banana report prints, with no traceback. Note its numbers for the user: the README's banana figures come from the plain 5-fold check.

- [ ] **Step 7: Commit**

```bash
git add "Model Training/train_final_model.py" tests/test_training_groups.py
git commit -m "Score the model honestly: copies stay together and count once"
```

### Task 4: Keep the photos the user accepted

**Files:**
- Create: `Apple Ripeness Extra Photos/<stage>/orchard_*.jpg`, `Apple Ripeness Extra Photos/SOURCES.md`

- [ ] **Step 1: Move each `new_apple_photos/<stage>/orchard_*.jpg` (20%–100%) to `Apple Ripeness Extra Photos/<stage>/`.** Leave `reject/` and the sheets.

Expected: the per-stage counts match what the user left in each folder, and `new_apple_photos/<stage>/` keeps only `_current_photos.jpg`.

- [ ] **Step 2: Write `SOURCES.md`.** It covers:
  - The credit and licence (with a link to https://creativecommons.org/licenses/by/4.0/) and the DOI link.
  - What was changed:
    - each apple cut out along its published outline and put on white
    - square-cropped
    - at most one apple per run of neighbouring photos
    - the stage assigned by hand by the project's author
  - The count per stage.

- [ ] **Step 3: Commit**

```bash
git add "Apple Ripeness Extra Photos"
git commit -m "Add hand-checked orchard apple photos for the 40%-100% stages"
```

### Task 5: Retrain and compare

- [ ] **Step 1: The "after" run**

Run (in the background, with the output kept as `train_after.log` in the scratch folder): `python -I -u "Model Training/train_final_model.py" --output <scratch>/svm_final_model_candidate.pkl`
Expected:
- The extra photos load, grouped by stage.
- The report shows original and extra photos separately.
- The original-photo mean is about 55–58%, and the extra-photo mean is about 80–85%.
- No traceback.

- [ ] **Step 2: Score the current app model on the extra photos** (a one-off check in the scratch folder; nothing in the repo changes)

For each extra photo, take the trainer's `detector_crop` (the app's own detect-and-crop), then run `predict_ripeness` with the committed `svm_final_model.pkl`. Count the right stages per stage, and the photos called Overripe or rejected.
Expected: few right (the throwaway check found 0–12% for 40%–80%).

- [ ] **Step 3: Stop. Show the user the before and after table** and ask whether to replace the app's apple model. The table covers:
  - the six-stage mean on the original photos
  - each stage
  - within one stage
  - the Not Apple check
  - the score on the new photos, before (Step 2) and after

### Task 6: Replace the apple model (only after the user's yes)

**Files:**
- Modify: `Model Training/svm_final_model.pkl`, `tests/apple_golden.json`

- [ ] **Step 1: Copy `<scratch>/svm_final_model_candidate.pkl` over `Model Training/svm_final_model.pkl`**, then run `python -I tests/make_apple_golden.py`.
Expected: `tests/apple_golden.json` is rewritten, with 24 records.

- [ ] **Step 2: Run the whole suite**

Run: `python -I -m unittest discover -s tests -v`
Expected: all tests pass.

- [ ] **Step 3: Commit**

```bash
git add "Model Training/svm_final_model.pkl" tests/apple_golden.json
git commit -m "Retrain the apple model with the extra orchard photos"
```
