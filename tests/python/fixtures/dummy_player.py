"""Testni igrači za `load_player` (BOT-01-TEST): učitavaju se kao datoteka i kao paket.

`DummyPlayer` uvijek bira prvu dopuštenu akciju i pamti primljene `kwargs`; `BezAct` nema
metodu `act`, pa ga `load_player` mora odbiti.
"""

from typing import Any

import numpy as np
from numpy.typing import NDArray


class DummyPlayer:
    def __init__(self, **kwargs: Any) -> None:
        self.name = "dummy"
        self.generation: int | None = None
        self.kwargs = kwargs

    def act(self, obs: dict[str, Any], action_mask: NDArray[np.bool_]) -> int:
        return int(np.flatnonzero(action_mask)[0])

    def reset(self) -> None:
        pass


class BezAct:
    def __init__(self) -> None:
        self.name = "bez_act"
        self.generation: int | None = None

    def reset(self) -> None:
        pass
