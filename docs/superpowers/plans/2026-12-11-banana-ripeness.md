# Banana Ripeness Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Let the user pick Apple or Banana and get a banana ripeness stage in photo, upload and live-camera modes, with apple behaviour unchanged.

**Architecture:** A small `FruitProfile` table (`module/fruits.py`) holds everything that differs per fruit: model file, stage order, reject label, shape tests, live colour mask, and whether touching fruit is split. Every pipeline entry point takes a `fruit` key (default `"apple"`) and looks up its profile, so existing callers and the apple path keep today's code and numbers.

**Tech Stack:** Python 3.12, OpenCV, scikit-learn 1.9.0 SVM, Streamlit 1.59 locally (deploy ≥1.62), streamlit-webrtc, stdlib `unittest`.

**Spec:** `docs/superpowers/specs/2026-12-11-banana-ripeness-design.md`

## Global Constraints

- Apple results must not change. On the photos in `tests/apple_golden.json`, the boxes, labels, confidences and live-camera boxes must match what was recorded before any change.
- Banana stages, in order: `Unripe`, `Half-ripe`, `Ripe`, `Overripe`. The reject label is `Not Banana`.
- The banana model is `Model Training/svm_banana_model.pkl`. It is trained with scikit-learn 1.9.0 and the same SVC settings as apples: C=10, gamma=0.01, rbf kernel, probability=True.
- The dataset lives in `Banana Ripeness Dataset/<stage>/*.jpg` and is git-ignored, as is `Banana Ripeness Dataset.zip`. The README credits BananaID: Mutrofin S., Fatichah C., Yuniarti A., Setiawan E. (2025), Mendeley Data V1, DOI 10.17632/h6n5srjjyw.1, CC BY 4.0.
- History needs no database change. Banana rows store `Banana: <stage>`, and apple rows are unchanged.
- No new dependencies. Run the tests from the repo root with `python -I -m unittest discover -s tests -v`. Each test file puts the repo root on `sys.path` itself.
- Anything that reads dataset photos runs with `python -I`, because the photos are downloaded data.
- Work happens on branch `banana-ripeness`, with one commit per task. Nothing is pushed, and the branch is merged into `main` only with the user's OK. Files keep LF line endings.

## Review Focus

1. **Fruit picker deselected:** the app must stay on a fruit. Use `required=True` on `st.segmented_control` (available in 1.59.2). Tested in Task 5 via `_selected_fruit`.
2. **Same photo, fruit switched:** the result is re-analysed and the PDF report regenerated, so an apple report is never shown for a banana. Tested in Task 5 (`_clear_analysis_state` drops `analysis_report_hash`).
3. **Banana model file missing** (for example, a deploy before the model is committed): banana results show "classification unavailable" instead of crashing, and apples are unaffected. Tested in Task 2.
4. **Banana held vertically or diagonally:** the dataset only has horizontal bananas, but these must still be detected. Tested in Task 1 (still images) and Task 4 (live).
5. **An apple shown in banana mode:** it gets no box, because the banana elongation floor rejects round fruit. Tested in Task 1. This is why apple photos are not needed as "Not Banana" training negatives, which departs from design item 5.

---

### Task 1: Fruit profiles and banana detection in still images

**Files:**
- Create: `module/fruits.py`, `tests/make_apple_golden.py`, `tests/apple_golden.json`, `tests/test_apple_unchanged.py`, `tests/test_detection.py`
- Modify: `module/object_detection.py` (`compute_shape_metrics`, new banana constants and `is_banana_shape`, `detect_objects`, `annotate_apples`), `module/Module1/preprocessing.py` (add `create_banana_candidate_mask`), `UI/image_pipeline.py:92-116` (`detect_apples`), `.gitignore`

**Interfaces:**
- Produces:
  - `FruitProfile` (frozen dataclass) with these fields:
    - `key: str`, `name: str`, `icon: str`, `model_path: Path`
    - `stages: tuple[str, ...]`, `reject_label: str`
    - `is_shape: Callable[[dict], bool]` (still images), `is_live_shape: Callable[[dict], bool]`
    - `live_rank_metric: str`, `split_touching: bool`
    - `candidate_mask: Callable[[np.ndarray], np.ndarray]`
    - method `history_label(label) -> str`: returns `label` for apple and `f"{name}: {label}"` otherwise
  - `APPLE`, `BANANA`, `FRUITS: dict[str, FruitProfile]`, and `get_profile(key: str | None) -> FruitProfile`. `None` gives `APPLE`; an unknown key raises `KeyError`. It reads `FRUITS` at call time.
  - `APPLE` values are today's: model `Model Training/svm_final_model.pkl`; stages `("20%", "40%", "60%", "80%", "100%", "Overripe")`; `Not Apple`; `is_shape=is_apple_shape`; `is_live_shape=partial(is_apple_shape, min_solidity=0.72, min_circularity=0.25, min_extent=0.48)`; `live_rank_metric="circularity"`; `split_touching=True`; `candidate_mask=create_apple_candidate_mask`.
  - `BANANA` values: `🍌`, `svm_banana_model.pkl`, the banana stages, `Not Banana`, `is_banana_shape` for both shape tests, `"solidity"`, `split_touching=False`, `create_banana_candidate_mask`.
  - `compute_shape_metrics` gains the key `"fill"` (area ÷ `minAreaRect` area). Existing keys are unchanged.
  - `is_banana_shape(metrics: dict) -> bool`.
  - `detect_objects(segmented_img, profile=None)`: `None` means `APPLE`, imported lazily to avoid an import cycle. It returns the same 4-tuple, and its messages use `profile.name`.
  - `annotate_apples(image, apples, name="Apple")`.
  - `create_banana_candidate_mask(image) -> np.ndarray`: a uint8 0/255 mask.
  - `detect_apples(source, fruit: str = "apple")`.

- [ ] **Step 1: Branch, dataset and ignore rules**

  - Run `git switch -c banana-ripeness`.
  - Copy the validated scratch extraction into `Banana Ripeness Dataset/` as `Unripe`, `Half-ripe` (renamed from `Half_Ripe`), `Ripe` and `Overripe`.
  - Add `Banana Ripeness Dataset/` and `Banana Ripeness Dataset.zip` to `.gitignore`.
  - Expected: 408 / 488 / 616 / 448 JPGs, and `git status` shows neither the folder nor the zip.

- [ ] **Step 2: Record the apple golden on unchanged code**

  `tests/make_apple_golden.py` takes the first 4 photos (sorted) of each apple class, 24 in total. For each it records:
  - the still boxes from `detect_apples`
  - `label` and `confidence` (6 decimal places) from `predict_ripeness` on every `crop_apple`
  - the live boxes from `ApplePredictionProcessor()._detect_apple_boxes(decode_image(...))`

  Call `cv2.setRNGSeed(0)` before each detect and each predict, because GrabCut is randomised. Run it with `python -I tests/make_apple_golden.py`, which writes `tests/apple_golden.json`.

- [ ] **Step 3: Golden test**

  `tests/test_apple_unchanged.py::test_matches_golden` repeats Step 2's procedure and requires:
  - boxes equal
  - labels equal
  - `abs(conf - golden) < 1e-6`

  Run it now; it must PASS on unchanged code.

- [ ] **Step 4: Write the failing detection tests** in `tests/test_detection.py`.

  The synthetic banana is a white 480×320 image with a filled ellipse: centre (240, 160), axes (110, 28), BGR (40, 200, 230).

  ```python
  def test_banana_profile_finds_rotated_banana(self):     # angles 0, 45, 90
      self.assertEqual(len(detect_objects(banana(angle), BANANA)[0]), 1)
  def test_apple_profile_rejects_banana_shape(self):      # same three images
      self.assertEqual(len(detect_objects(banana(angle), APPLE)[0]), 0)
  def test_banana_profile_rejects_round_fruit(self):      # red (40, 40, 200) disc, r=60
      self.assertEqual(len(detect_objects(disc, BANANA)[0]), 0)
      self.assertEqual(len(detect_objects(disc, APPLE)[0]), 1)
  def test_banana_dataset_detection_rate(self):           # skip if dataset folder missing
      # 25 photos per stage, random.Random(1); a photo passes when it gets >= 1 box
      self.assertGreaterEqual(boxed, 97)                  # of 100
  def test_apples_not_boxed_in_banana_mode(self):         # first 2 sorted photos per apple class
      self.assertLessEqual(boxed_in_banana_mode, 2)       # of 12
  def test_profiles(self):
      self.assertIs(get_profile(None), APPLE)
      self.assertIs(get_profile("banana"), BANANA)
      with self.assertRaises(KeyError): get_profile("kiwi")
      self.assertEqual(BANANA.history_label("Ripe"), "Banana: Ripe")
      self.assertEqual(APPLE.history_label("80%"), "80%")
  ```

- [ ] **Step 5: Run the tests** with `python -I -m unittest tests/test_detection.py -v`. Expected: FAIL with `ModuleNotFoundError: module.fruits`.

- [ ] **Step 6: Implement.**

  Starting banana constants in `object_detection.py`:

  | Constant | Value |
  |---|---|
  | `BANANA_MIN_ELONGATION` | 1.8 |
  | `BANANA_MAX_ELONGATION` | 7.0 |
  | `BANANA_MIN_SOLIDITY` | 0.65 |
  | `BANANA_MIN_CIRCULARITY` | 0.28 |
  | `BANANA_MIN_FILL` | 0.55 |

  `is_banana_shape` has no aspect limit, so it works at any angle.

  When `profile.split_touching` is False, `detect_objects` skips the watershed and uses the external contours of the trimmed candidate mask. Everything after that is unchanged: polygon smoothing, area filter, relative-size filter and annotation.

  Starting HSV ranges for `create_banana_candidate_mask`, followed by `apply_opening` then `apply_closing` as in the apple mask:

  | Colour | Lower | Upper |
  |---|---|---|
  | Green | [30, 45, 35] | [90, 255, 255] |
  | Yellow | [15, 60, 60] | [38, 255, 255] |
  | Brown | [5, 60, 30] | [20, 255, 200] |

- [ ] **Step 7: Calibrate**

  Run the tests. If the dataset rate is below 97, print how many photos each limit rejects and loosen only that limit. Record the measured ranges in a comment by the constants, as the apple constants do. Expected: `test_detection` and `test_apple_unchanged` both PASS.

- [ ] **Step 8: Commit** the design doc, this plan, `.gitignore`, the code and the tests:

  ```
  git commit -m "Detect bananas in still images with per-fruit profiles"
  ```

### Task 2: Classify with the picked fruit's model; label banana history rows

**Files:**
- Modify: `module/classification.py` (`_load_artifacts`, `predict_ripeness`), `UI/image_pipeline.py:50-59,133-230` (`ImageAnalysis`, `analyse_image`), `UI/analysis_repository.py:114`
- Test: `tests/test_classification.py`

**Interfaces:**
- Consumes: `get_profile` and `FruitProfile.model_path`, `.reject_label`, `.name` and `.history_label` from Task 1.
- Produces:
  - `predict_ripeness(image, *, fast=False, fruit="apple") -> dict`. It returns the same keys as today; `"is_apple"` now means "is the picked fruit".
  - `_load_artifacts(model_path: Path)`, cached with `lru_cache(maxsize=4)`.
  - `ImageAnalysis.fruit: str = "apple"`, as the last field.
  - `analyse_image(image_bytes, fruit="apple")`. Its rejection message reads "not recognised as a banana" (or "an apple").
  - History rows store `get_profile(analysis.fruit).history_label(apple.label)`.

- [ ] **Step 1: Write the failing test** `test_missing_banana_model_reports_error`.

  Use `mock.patch.dict(module.fruits.FRUITS, {"banana": dataclasses.replace(BANANA, model_path=Path("missing.pkl"))})`. Then run `analyse_image(<bytes of the first sorted Ripe photo>, fruit="banana")`. Assert:
  - there is at least one result
  - every result has label `"Unavailable"` and a `classification_error` containing `"not found"`
  - `analysis.fruit == "banana"`

- [ ] **Step 2: Run** `python -I -m unittest tests/test_classification.py -v`. Expected: FAIL with `TypeError: unexpected keyword 'fruit'`.

- [ ] **Step 3: Implement** the interfaces above. `fast=True` keeps using the apple colour mask, since nothing calls it.

- [ ] **Step 4: Run** `test_classification` and `test_apple_unchanged`. Expected: both PASS.

- [ ] **Step 5: Commit**

  ```
  git commit -m "Classify with the picked fruit's model; label banana history rows"
  ```

### Task 3: Train the banana model

**Files:**
- Modify: `Model Training/train_final_model.py`, `README.md`
- Create: `Model Training/svm_banana_model.pkl`
- Test: `tests/test_classification.py`

**Interfaces:**
- Consumes: `get_profile`, and `detect_apples(source, fruit)` from Task 1.
- Produces: the CLI `python -I "Model Training/train_final_model.py" --fruit {apple,banana} [--output PATH] [--whole-images]`.
  - `--fruit apple` (the default) uses today's dataset, negatives folder and output path.
  - `DATASET_DIRS = {"apple": "Apple Ripeness Levels Image Dataset", "banana": "Banana Ripeness Dataset"}`, both under `REPO_ROOT`.
  - Both fruits use the negatives in `not_apple_images`, labelled with `profile.reject_label`.
  - `detector_crop(path, fruit)`.
  - The default output is `profile.model_path`.
  - New `report_stage_accuracy(pipeline, X, y_encoded, encoder)`: stratified 5-fold, `random_state=42`. It prints per-stage recall and overall accuracy before the final fit.

- [ ] **Step 1: Write the failing test** `test_banana_model_classes` (skip it if the dataset is missing).
  - The pickle's `label_encoder.classes_` must be exactly {`Half-ripe`, `Not Banana`, `Overripe`, `Ripe`, `Unripe`}.
  - `predict_ripeness(crop of the first sorted Ripe photo, fruit="banana")["label"]` must be one of `BANANA.stages`.
- [ ] **Step 2: Run it.** Expected: FAIL with `FileNotFoundError` (no model yet).
- [ ] **Step 3: Implement** the CLI changes.
- [ ] **Step 4: Train in the background**

  ```
  python -I "Model Training/train_final_model.py" --fruit banana > <scratchpad>/banana_train.log 2>&1
  ```

  This takes roughly 1–2 s per photo for about 2,000 photos. **Gate:** overall cross-validated accuracy must be ≥ 70%, and "real bananas wrongly rejected" ≤ 5%. Otherwise stop and report to the user before Task 4.
- [ ] **Step 5: Run** `test_classification`. Expected: PASS. Note the per-stage numbers for the README.
- [ ] **Step 6: README.** Add a "Banana model" section covering:
  - the dataset link and folder layout, with the renamed stages
  - the training command
  - the measured accuracy
  - the CC BY credit from Global Constraints
- [ ] **Step 7: Commit** the model, the script and the README:

  ```
  git commit -m "Train the banana ripeness model"
  ```

### Task 4: Banana in the live camera

**Files:**
- Modify: `module/Module1/live_camera.py` (`ApplePredictionProcessor`, `_detect_apple_boxes`, `_classify_roi`, `_track_prediction` and `_draw_overlay` text, `live_camera_classification`), `module/Module1/preprocessing.py` (calibrate the banana ranges)
- Test: `tests/test_live_camera.py`

**Interfaces:**
- Consumes: `FruitProfile.candidate_mask`, `.is_live_shape`, `.live_rank_metric`, `.key` and `.name`.
- Produces:
  - `ApplePredictionProcessor(profile: FruitProfile = APPLE)`.
  - `live_camera_classification(fruit: str = "apple")`:
    - the webrtc key is `f"{fruit}-live-camera"`, so the apple key is unchanged
    - `video_processor_factory=partial(ApplePredictionProcessor, get_profile(fruit))`
  - On-screen text uses `profile.name`, e.g. "No bananas detected." and "hold the banana steady".

- [ ] **Step 1: Write the failing tests**

  ```python
  def test_live_banana_box(self):        # 640x480 BGR (128,128,128) frame; ellipse centre (320,240),
                                         # axes (150,38), 30 degrees, BGR (40,200,230)
      boxes = ApplePredictionProcessor(BANANA)._detect_apple_boxes(frame)
      self.assertEqual(len(boxes), 1)    # and the box contains (320, 240)
      self.assertEqual(len(ApplePredictionProcessor(APPLE)._detect_apple_boxes(frame)), 0)
  def test_live_round_fruit_not_banana(self):   # red disc r=70 on the same frame
      self.assertEqual(len(ApplePredictionProcessor(BANANA)._detect_apple_boxes(frame)), 0)
      self.assertEqual(len(ApplePredictionProcessor(APPLE)._detect_apple_boxes(frame)), 1)
  def test_banana_colour_mask_coverage(self):   # skip if dataset missing; 10 sorted photos per stage
      # share of the detected banana blob (non-white pixels inside the largest
      # detect_apples(fruit="banana") box) covered by create_banana_candidate_mask
      self.assertGreaterEqual(median_share_per_stage[stage], 0.90)  # every stage
  ```

- [ ] **Step 2: Run** `python -I -m unittest tests/test_live_camera.py -v`. Expected: FAIL with `TypeError` (the processor takes no profile yet).
- [ ] **Step 3: Implement.**
  - The live detector uses `profile.candidate_mask` and `profile.is_live_shape`.
  - It sorts candidates by `metrics[profile.live_rank_metric]`.
  - `_classify_roi` uses `profile.candidate_mask` and `predict_ripeness(roi, fruit=profile.key)`.
- [ ] **Step 4: Calibrate the brown range** if any stage's coverage is below 0.90 (most likely Overripe). Record the measured coverage in a comment.
- [ ] **Step 5: Run** all tests. Expected: PASS, including the live boxes in `test_apple_unchanged`.
- [ ] **Step 6: Commit**

  ```
  git commit -m "Detect and classify bananas in the live camera"
  ```

### Task 5: Fruit picker, banana results and report

**Files:**
- Modify: `UI/interface.py`, `UI/styles.css`, `module/report.py`
- Test: `tests/test_report_ui.py`

**Interfaces:**
- Consumes: `get_profile`, `analyse_image(…, fruit)` and `live_camera_classification(fruit)` from earlier tasks.
- Produces, in `interface.py`:
  - `_selected_fruit(state: Mapping) -> str`, which returns `state.get("scan_fruit") or "apple"`
  - `_clear_analysis_state(state=st.session_state)`, which also pops `analysis_report_hash`
  - `_ordered_probabilities(probabilities, stages)`
- Produces, in `report.py`:
  - `create_pdf_report(*, mode, results, metadata=None, include_images=False, fruit="apple")`
  - `generate_gemini_summary(mode, summary, fruit="apple")`
  - `_build_prompt(mode, summary, profile)` and `_fallback_sections(mode, summary, profile)`
  - `_ordered_labels(labels, order=CLASS_ORDER)`
  - The title is `f"{name} Ripeness Assessment Report"`. Every "apple" word comes from `profile.name` or `profile.name.lower()`, so apple text is unchanged.

- [ ] **Step 1: Write the failing tests**

  ```python
  def test_selected_fruit(self):
      self.assertEqual(_selected_fruit({}), "apple")
      self.assertEqual(_selected_fruit({"scan_fruit": None}), "apple")
      self.assertEqual(_selected_fruit({"scan_fruit": "banana"}), "banana")
  def test_clear_state_drops_report_hash(self):
      state = {"analysis_report_hash": "x"}; _clear_analysis_state(state)
      self.assertNotIn("analysis_report_hash", state)
  def test_banana_probability_order(self):
      self.assertEqual(_ordered_probabilities({"Ripe": .5, "Unripe": .2, "Overripe": .3}, BANANA.stages),
                       [("Unripe", .2), ("Ripe", .5), ("Overripe", .3)])
  def test_banana_prompt(self):   # summary of one result: id 1, "Ripe", 0.9, {"Ripe": .9, "Unripe": .1}
      prompt = _build_prompt("single", summary, BANANA)
      self.assertIn("banana ripeness", prompt); self.assertIn("Banana 1:", prompt)
      self.assertNotIn("apple", prompt.lower())
  def test_apple_prompt_wording_kept(self):
      prompt = _build_prompt("single", summary_80, APPLE)
      self.assertIn("apple ripeness", prompt); self.assertIn("Apple 1:", prompt)
  ```

- [ ] **Step 2: Run** `python -I -m unittest tests/test_report_ui.py -v`. Expected: FAIL with `ImportError` / `TypeError`.
- [ ] **Step 3: Implement.**
  - **Picker:** at the top of `render_scan_input`, below the "Input" subheader, add `st.segmented_control("Fruit", options=["apple", "banana"], default="apple", required=True, format_func=lambda k: f"{get_profile(k).icon} {get_profile(k).name}", key="scan_fruit", on_change=_clear_analysis_state, label_visibility="collapsed", width="stretch")`.
  - **Hero:** `main()` reads `_selected_fruit(st.session_state)` before drawing the hero; the `<h1>` becomes `f"{name} Ripeness"`.
  - **Pass the fruit on:** to `analyse_image`, `live_camera_classification`, `_ordered_probabilities(…, profile.stages)` and `create_pdf_report(…, fruit=analysis.fruit)`.
  - **Wording:** replace the visible apple words in the scan, result and report sections with the profile name: "Center one …", "Take a … photo", "Drop … images", "… found", "Detected …", "… #n", "…(s) classified", and the `…_ripeness_report_*.pdf` file name.
  - **CSS:** in `styles.css`, set `.st-key-scan_fruit [role="radiogroup"] { grid-template-columns: repeat(2, minmax(0, 1fr)); }`.
- [ ] **Step 4: Run** all tests. Expected: PASS.
- [ ] **Step 5: Commit**

  ```
  git commit -m "Add the Apple/Banana picker and banana results"
  ```

### Task 6: Check everything

- [ ] **Step 1: Run all tests** with `python -I -m unittest discover -s tests -v`. Expected: all PASS, with the dataset tests run rather than skipped.
- [ ] **Step 2: Check in the browser**, using preview `apple-ripeness-app` and guest mode:
  - Banana → upload one Ripe and one Overripe dataset photo. Expect one box each, banana stage labels, and a report whose title reads "Banana Ripeness".
  - Switch to Apple. The result must clear. Upload one golden apple photo and expect the golden label and confidence.
  - At 375 px width, the picker shows two equal buttons and the hero title follows the fruit.
- [ ] **Step 3: Clean up.** Run `git checkout -- '*.pyc'`. `git status` must be clean apart from the untracked `.claude/`.
- [ ] **Step 4: Ask the user** before merging `banana-ripeness` into `main`. Do not push.
