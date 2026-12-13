# Extra apple photos: where they come from

The 182 photos in this folder are apples cut out of public orchard photos:

> Dandan Wang and Bo Wang, "A Multi-Stage, Pixel-Level Annotated Apple Dataset for Precision Agriculture Research", Mendeley Data, V4. https://doi.org/10.17632/gfcmdbvw65.4

The dataset is published under the Creative Commons Attribution 4.0 International licence (CC BY 4.0): https://creativecommons.org/licenses/by/4.0/

## What was changed

- Each apple was cut out along the outline published with the dataset, put on a white background, and centred in a square.
- Only whole apples were used: at least 80 pixels across, not hidden by leaves, other apples or the photo's edge. One apple per photo. Neighbouring photos often show the same apple, so no two come from photos numbered within three of each other, or from two copies of one photo.
- The dataset labels apples only as immature, semi-mature or mature. The stage here was first guessed from that label and the apple's redness, then checked by hand by the project's author.
- Each file is named after the orchard photo it came from: `orchard_IMG_1274.jpg` came from `IMG_1274.jpg`.
- `Model Training/make_extra_apple_photos.py` made them.

## Photos per stage

| Stage | Photos |
|---|---|
| 40% | 70 |
| 60% | 44 |
| 80% | 46 |
| 100% | 22 |
| **Total** | **182** |

`Model Training/train_final_model.py` trains on this folder together with the main dataset, and reports how the model does on these photos apart from the original ones.
