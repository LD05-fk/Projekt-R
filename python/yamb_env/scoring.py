"""Pomoćne funkcije bodovanja: omotači oko `_core.score` i `_core.column_totals`."""

from collections.abc import Sequence

import numpy as np
from numpy.typing import ArrayLike, NDArray

from yamb_env import _core


def score(row: int, dice: Sequence[int]) -> int:
    """Bodovi za upis kockica `dice` u redak `row` (0–13)."""
    return _core.score(row, list(dice))


def column_totals(board: ArrayLike) -> NDArray[np.int32]:
    """Zbrojevi po stupcu, `int32[4, 5]`: upper, bonus, middle, lower, total."""
    ploca = np.asarray(board, dtype=np.int16)
    if ploca.shape != (4, 14):
        raise ValueError(f"ploča mora biti oblika (4, 14), dobiveno {ploca.shape}")
    return _core.column_totals(ploca)
