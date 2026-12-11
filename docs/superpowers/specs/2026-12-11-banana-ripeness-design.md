# Banana ripeness: design

Date: 2026-12-11. Status: draft, waiting for approval.

## Why

The app only assesses apples. The goal is to support more fruits, starting with banana, because its skin changes colour as it ripens (green to yellow to brown). That suits the app's colour-and-texture model, and a good labelled dataset exists.

Success: after picking Banana, any input method (photo, upload, live camera) gives a banana ripeness stage with a confidence, the same way apples work now.

## Goals

- Banana works in all three input methods.
- It uses the dataset's four stages (Unripe, Half-ripe, Ripe, Overripe) plus a "Not Banana" rejection class.
- Adding a third fruit later means a new profile, dataset and trained model, with no rework.

## Non-goals

- The app working out by itself which fruit is in the photo.
- Bunches of bananas, or different fruits in one photo. Each box holds one banana.
- Any change to the apple model, its classes or its dataset.

## Anti-goals

- Apple results changing. On the same photos, apple detection and classification must give the same results as before.
- Leaves and sticks coming back as false boxes in apple mode.

## Data (checked 2026-12-11)

- **Source:** BananaID on Mendeley Data, DOI 10.17632/h6n5srjjyw.1. It is licensed CC BY 4.0, so the README must credit the authors.
- **File:** `Banana Ripeness Dataset.zip` holds 1,960 JPGs at 384×256 in four folders: Unripe 408, Half_Ripe 488, Ripe 616, Overripe 448.
- **What the photos show:** one banana per photo, shot from above on a plain light-grey background. Every banana lies horizontally. They come from five Indonesian varieties.
- **Risk:** the Ambon Lumut variety stays green when ripe, so colour alone may confuse Unripe and Ripe for it. Expect lower accuracy than apples, which reach 96.7% on held-out detector crops.

## What the current code does with bananas

Tested on 100 photos, 25 per stage:

- **Cutting out the banana works:** segmentation and the candidate blob succeed on 100/100 photos, and trimming removes the stalk.
- **The apple shape test rejects every banana (100/100).** The cause is `MAX_ASPECT` 1.6 and `MAX_ELONGATION` 1.7, the leaf filter. The bananas measure:
  - elongation 2.2–5.9 (median 3.0)
  - solidity 0.73–0.99
  - circularity 0.36–0.69
  - axis-aligned extent 0.46–0.84
  - 3–11% of the photo's area
- **Speed:** detection takes 0.11 s per photo.

## Approaches

1. **A fruit picker with one model per fruit (chosen).** The user picks Apple or Banana. Each fruit has its own detector limits, colour ranges and model, and the apple code keeps its current numbers. The cost is one extra tap.
2. **Detecting the fruit automatically (rejected).** The detector would have to accept long and round shapes at once, which lets leaves and sticks back in for apples. It would also need an extra fruit-type model, or the apples retrained into one combined model. That is more work and puts the apple results at risk.
3. **A separate banana page or app (rejected).** It would duplicate the UI.

## Design

1. **Fruit profiles.** One small table in a new `module/fruits.py` holds, for each fruit:
   - its name and model file
   - its stage order and "Not X" label
   - its shape limits and the colour ranges the live camera uses
   - whether touching fruit is split with watershed

   The apple entry holds today's values.
2. **Detection (photo and upload).** `detect_objects` takes the profile. For banana:
   - no aspect limit, so any orientation works
   - elongation of roughly 1.8–7
   - minimum solidity and circularity taken from the dataset
   - extent measured on the rotated box, so a diagonal banana isn't penalised
   - no watershed split, which would cut a long banana into pieces

   The exact numbers are calibrated on the dataset, as the apple limits were.
3. **Live camera.** `_detect_apple_boxes` takes the profile: banana colour ranges (green, yellow, brown) and the banana shape limits. The tracker is unchanged. Changing the fruit restarts detection.
4. **Classification.** `predict_ripeness(image, fruit=...)` loads that fruit's model (`svm_banana_model.pkl`), cached per fruit. It uses the same features as apples.
5. **Training.** `train_final_model.py --fruit banana` trains on detector crops, as for apples. The "Not Banana" class learns from the existing 60 not-apple photos plus a sample of apple photos, so an apple shown in banana mode gets rejected. The script reports held-out accuracy per stage.
6. **Screens.** A fruit picker (Apple / Banana) sits at the top of the Input card.
   - Changing the fruit clears the current result.
   - The hero title follows the fruit, e.g. "Banana Ripeness".
   - The result card, probability chart, PDF report and Gemini summary use the fruit's name, stage names and stage order.
7. **History.** There is no database change. Banana results are saved with the label prefixed ("Banana: Ripe"), so they can't be confused with apple's "Overripe". `apple_count` holds the number of fruits found.
8. **Dataset in the repo.**
   - The photos are unzipped to `Banana Ripeness Dataset/`, which is git-ignored (51 MB). The downloaded zip is git-ignored too.
   - The README gets the source link and the CC BY credit.
   - Only the trained model is committed, since the deployed app doesn't need the photos.

## Checks

- **Banana accuracy:** held-out accuracy per stage on detector crops.
- **Apples unchanged:** the same boxes and labels as before on a fixed sample of apple photos, in both the upload and live-camera detectors.
- **In the browser:** both fruits through photo and upload, at phone and desktop widths.

## Left to the builder

- Exact colour ranges and shape limits, calibrated on the data.
- The training subset size, if feature extraction is slow.
- How the picker looks.

## Calls made without asking (correct any)

- Banana first, with an Apple/Banana picker instead of automatic detection.
- Single bananas only.
- The hero title follows the picked fruit. The repo and project names stay the same.
- The dataset is git-ignored and only the model is committed.
- History labels get a fruit prefix instead of a new database column.
