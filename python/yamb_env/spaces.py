"""Gymnasium prostori opažanja za `obs_mode` "dict" i "flat" (api/env.md §Prostori)."""

from typing import Any

import numpy as np
from gymnasium import spaces

from yamb_env.constants import FLAT_OBS_DIM
from yamb_env.errors import InvalidConfigError


def observation_space(obs_mode: str) -> spaces.Space[Any]:
    """Prostor opažanja za zadani `obs_mode`; dijele ga `YambEnv` i `YambVecEnv`."""
    if obs_mode == "dict":
        return spaces.Dict(
            {
                "board": spaces.Box(-1, 120, shape=(4, 14), dtype=np.int16),
                "dice": spaces.Box(1, 6, shape=(5,), dtype=np.uint8),
                "roll": spaces.Box(1, 3, shape=(), dtype=np.int8),
                "announced": spaces.Box(-1, 13, shape=(), dtype=np.int8),
                "turn": spaces.Box(0, 56, shape=(), dtype=np.int16),
            }
        )
    if obs_mode == "flat":
        return spaces.Box(0.0, 1.0, shape=(FLAT_OBS_DIM,), dtype=np.float32)
    raise InvalidConfigError(f"neispravan obs_mode '{obs_mode}' (dopušteno 'dict' ili 'flat')")
