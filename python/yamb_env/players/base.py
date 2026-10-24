"""Sučelje igrača: svaki bot, agent ili čovjek je `Player` (api/players.md)."""

from typing import Any, Protocol, runtime_checkable

import numpy as np
from numpy.typing import NDArray


@runtime_checkable
class Player(Protocol):
    """Igrač koji iz opažanja i maske bira jednu akciju 0–101."""

    name: str
    generation: int | None

    def act(self, obs: dict[str, Any], action_mask: NDArray[np.bool_]) -> int: ...

    def reset(self) -> None: ...


@runtime_checkable
class BatchPlayer(Player, Protocol):
    """Igrač koji bira akcije za n partija odjednom (za `YambVecEnv`)."""

    def act_batch(
        self, obs: dict[str, NDArray[Any]], action_masks: NDArray[np.bool_]
    ) -> NDArray[np.int64]: ...
