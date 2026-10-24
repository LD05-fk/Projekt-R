"""Ugrađeni botovi nad opažanjem (Python/NumPy): `random`, `greedy`."""

from typing import Any

import numpy as np
from numpy.typing import NDArray


class RandomPlayer:
    """Jednoliko nasumična dopuštena akcija; niz ovisi o seedu i redoslijedu poziva."""

    def __init__(self, seed: int = 0) -> None:
        self.name = "random"
        self.generation: int | None = None  # load_player ga može postaviti
        self._rng = np.random.Generator(np.random.PCG64(seed))

    def act(self, obs: dict[str, Any], action_mask: NDArray[np.bool_]) -> int:
        """Jedna nasumična akcija `a` s `action_mask[a] == True`."""
        dopustene = np.flatnonzero(action_mask)
        if dopustene.size == 0:
            raise ValueError("RandomPlayer.act: nema dopuštenih akcija")  # kao bots::random_action
        return int(self._rng.choice(dopustene))

    def reset(self) -> None:
        """Generator se namjerno NE vraća na početak."""
