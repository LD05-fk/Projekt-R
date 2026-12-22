"""Deterministički testni igrači za `yamb eval` (EVAL-02-TEST): uvijek prva dopuštena akcija.

`FirstLegal` nema `act_batch` pa igra u procesima, a `FirstLegalBatch` igra isto kroz
`YambVecEnv`. Uz argument `obs_mode` igrač traži taj oblik opažanja i pri svakom potezu
provjeri da ga je i dobio.
"""

from typing import Any

import numpy as np
from numpy.typing import NDArray

DULJINA_FLAT = 164


def _provjeri_flat(obs: Any, oblik: tuple[int, ...]) -> None:
    assert isinstance(obs, np.ndarray), type(obs)
    assert obs.dtype == np.float32
    assert obs.shape == oblik


class FirstLegal:
    def __init__(self, obs_mode: str | None = None, **kwargs: Any) -> None:
        self.name = "first_legal"
        self.generation: int | None = None
        self.kwargs = kwargs
        # Bez argumenta atribut ne postoji, kao kod igrača koji za obs_mode ne zna.
        if obs_mode is not None:
            self.obs_mode = obs_mode

    def act(self, obs: Any, action_mask: NDArray[np.bool_]) -> int:
        if getattr(self, "obs_mode", "dict") == "flat":
            _provjeri_flat(obs, (DULJINA_FLAT,))
        else:
            assert isinstance(obs, dict), type(obs)
        return int(np.flatnonzero(action_mask)[0])

    def reset(self) -> None:
        pass


class FirstLegalBatch(FirstLegal):
    def act_batch(self, obs: Any, action_masks: NDArray[np.bool_]) -> NDArray[np.int64]:
        if getattr(self, "obs_mode", "dict") == "flat":
            _provjeri_flat(obs, (len(action_masks), DULJINA_FLAT))
        else:
            assert isinstance(obs, dict), type(obs)
        # argmax nad bool vraća prvi True u retku.
        return action_masks.argmax(axis=1)
