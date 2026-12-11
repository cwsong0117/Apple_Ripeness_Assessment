"""Everything that differs between the fruits the app can assess.

Each pipeline step takes a fruit key ("apple" or "banana") and looks up its
profile here, so adding a fruit means adding a profile, not new code paths.
"""
from __future__ import annotations

from dataclasses import dataclass
from functools import partial
from pathlib import Path
from typing import Callable

import numpy as np

from module.Module1.preprocessing import (
    create_apple_candidate_mask,
    create_banana_candidate_mask,
)
from module.object_detection import is_apple_shape, is_banana_live_shape, is_banana_shape

MODEL_DIR = Path(__file__).resolve().parents[1] / "Model Training"


@dataclass(frozen=True)
class FruitProfile:
    key: str
    name: str
    icon: str
    model_path: Path
    # Ripeness stages from least to most ripe, in the order results are shown.
    stages: tuple[str, ...]
    # Model class meaning "this is not the picked fruit".
    reject_label: str
    # Shape tests for a blob in a still photo and in the live camera.
    is_shape: Callable[[dict], bool]
    is_live_shape: Callable[[dict], bool]
    # When live-camera boxes overlap, the one scoring highest on this metric is kept.
    live_rank_metric: str
    # Split touching fruit with a watershed (it would cut a banana in two).
    split_touching: bool
    # Classify the fruit cut out turned level: the banana photos it learns from are all level.
    straighten: bool
    # Colour mask used by the live camera, where there is no segmentation.
    candidate_mask: Callable[[np.ndarray], np.ndarray]

    def history_label(self, label: str) -> str:
        """The label stored in history; apple rows keep the form they always had."""
        return label if self.key == "apple" else f"{self.name}: {label}"


APPLE = FruitProfile(
    key="apple",
    name="Apple",
    icon="🍎",
    model_path=MODEL_DIR / "svm_final_model.pkl",
    stages=("20%", "40%", "60%", "80%", "100%", "Overripe"),
    reject_label="Not Apple",
    is_shape=is_apple_shape,
    is_live_shape=partial(
        is_apple_shape, min_solidity=0.72, min_circularity=0.25, min_extent=0.48
    ),
    live_rank_metric="circularity",
    split_touching=True,
    straighten=False,
    candidate_mask=create_apple_candidate_mask,
)

BANANA = FruitProfile(
    key="banana",
    name="Banana",
    icon="🍌",
    model_path=MODEL_DIR / "svm_banana_model.pkl",
    stages=("Unripe", "Half-ripe", "Ripe", "Overripe"),
    reject_label="Not Banana",
    is_shape=is_banana_shape,
    is_live_shape=is_banana_live_shape,
    live_rank_metric="solidity",
    split_touching=False,
    straighten=True,
    candidate_mask=create_banana_candidate_mask,
)

FRUITS: dict[str, FruitProfile] = {profile.key: profile for profile in (APPLE, BANANA)}


def get_profile(key: str | None) -> FruitProfile:
    """The profile for ``key``; ``None`` means apple. An unknown key raises KeyError."""
    return FRUITS["apple" if key is None else key]
