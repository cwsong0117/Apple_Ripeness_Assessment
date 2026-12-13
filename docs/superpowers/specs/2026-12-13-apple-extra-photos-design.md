# Apple ripeness: more photos, honest score — design

Date: 2026-12-13. Status: approved by the user on 2026-12-13, including the download.

## Why

The training script reports 96.5% for the apple model. On apples it has not seen, the model names the right stage only about half the time (51–55%).

The cause is too few different apples. Each of the 20%–80% stages has 100 files, but only 11–14 different apples; the rest are rotated or mirrored copies. The usual 5-fold test puts copies on both sides, so it mostly checks photos the model has already seen. Retuning the model's settings gains only 1–3 points.

Success: the honest score goes up clearly, mainly for 20%–80%. From now on the training script reports the honest score, not the inflated one.

## Goals

- Keep the six stages: 20%, 40%, 60%, 80%, 100%, Overripe. This is the user's decision.
- Add about 40 new, different apples to each of 20%, 40%, 60% and 80%, and up to 20 to 100%, all from free public photos.
- The user confirms the stage of every new photo.
- The training script scores the model with all copies of a photo on the same side of the test.
- Report before and after numbers measured the same way.

## Non-goals

- Changing the stages, the app's screens, the banana model, the features or the model type.
- Photos from the user's own camera. They could be added later as a real-world test.

## Anti-goals

- Counting rotated copies as new apples.
- Replacing the app's apple model before the user has seen the before and after numbers and said yes.
- Using photos without crediting their authors, which CC BY 4.0 requires.
- Changing `Apple Ripeness Levels Image Dataset/`. SVM.py, RandomForest.py, CNN.py and compare_model.py read it, and so do the banana model's apple negatives and the tests.

## Data (checked 2026-12-13)

- **Source:** "A Multi-Stage, Pixel-Level Annotated Apple Dataset for Precision Agriculture Research" by Dandan Wang and Bo Wang. Mendeley Data V4, DOI 10.17632/gfcmdbvw65.4, licence CC BY 4.0.
- **File:** `dataset-20260508.zip`, 277 MB. The download needs the user's OK.
- **Content:** 1,124 photos from one orchard in Shaanxi, China, taken 2017–2019. They show 2,573 apples, each outlined pixel by pixel and labelled:
  - immature (green): 921
  - semi-mature (turning red): 813
  - mature (red): 839
- **Risks:**
  - It is one orchard, probably one variety, of apples on the tree, often partly hidden by leaves.
  - The current photos are mixed varieties cut out on white. Cutting each orchard apple out onto white narrows the gap, but the score on the original photos may improve less than on new ones.
- **Considered and dropped:**
  - Roboflow "apple classification" (555 photos, CC BY 4.0): it has no published version to download, forking it needs an account, and photo quality is mixed.
  - Mendeley multispectral apples: only 20 apples are graded for ripeness, and they are lit with coloured narrowband light.

## Approaches

1. **Public photos sorted into the six stages (chosen by the user).** This gives the most different apples for the least work from the user, and the user still decides each stage.
2. **The user's own photos (not chosen).** This means the most work, and unripe apples are hard to find in shops.
3. **Retuning only (not chosen).** It gains 1–3 points, about as much as the score varies between test runs.

## Design

1. **Download.** The zip is unpacked into its own folder outside the project. Python reads it with `-I`.
2. **Cut-outs.** A one-off script, `Model Training/make_extra_apple_photos.py`, turns the orchard photos into single-apple photos:
   - It skips apples that are small, cut off by the photo's edge, or mostly hidden.
   - It cuts each apple out along its outline, places it on white, and crops with a margin.
   - It takes at most one apple per orchard photo, so each new photo is a different apple in different light.
3. **First sort.** The dataset's own label narrows the choice:
   - green → 20% or 40%
   - turning → 40%, 60% or 80%
   - red → 80% or 100%

   How much of the skin is red then picks the stage within that range. The script makes about 60 candidates for each of 20%–80% and about 25 for 100%, roughly 270 photos to check.
4. **The user checks.** The candidates go into `new_apple_photos/` in the project, with one folder per stage plus `reject`. A sheet of the current photos for each stage sits alongside, for comparison. In File Explorer, with large icons, the user drags wrong photos to the right folder or to `reject`.
5. **Keep.** The accepted photos move to a new folder, `Apple Ripeness Extra Photos/<stage>/`. It holds a `SOURCES.md` that credits the dataset and says what was changed: apples cut out on white and sorted by hand. The original dataset folder stays as it is.
6. **Training script** (`Model Training/train_final_model.py`):
   - For apple, it also loads `Apple Ripeness Extra Photos/`.
   - It groups near-copies: a dHash taken over the 8 rotations and mirrors, with copies within 2 of 64 bits. Looser matching links different apples. It keeps one file per group, so copies no longer count several times.
   - It scores with StratifiedGroupKFold, averaged over 5 splits. The report covers each stage, a within-one-stage figure, the Not Apple check, and original versus new photos separately.
   - Banana training uses the same honest scoring and copy removal. The banana model itself is not retrained.
   - A unit test checks the grouping: a rotated or mirrored copy joins its original's group, and a different photo does not.
7. **Before and after.**
   - Before: the current settings with the original photos only, scored honestly.
   - After: the same, with the extra photos added.
   - The new model is saved to a separate file. `Model Training/svm_final_model.pkl` is replaced only after the user says yes.
   - At that point `tests/apple_golden.json` is regenerated, because the change to apple results is intended this time.
8. **Tests.** `python -I -m unittest discover -s tests` passes.

## Left to the builder

- The exact size and hiding limits, and the redness cut points.
- How to read the dataset's outline format.
- The script and folder details not fixed above.
