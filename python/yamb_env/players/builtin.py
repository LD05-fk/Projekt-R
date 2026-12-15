"""Ugrađeni botovi nad opažanjem (Python/NumPy): `random`, `greedy`."""

from threading import Lock
from typing import Any

import numpy as np
from numpy.typing import NDArray

from yamb_env import _core
from yamb_env.actions import announce, write
from yamb_env.constants import N_COLS, N_DICE, N_ROWS

_PRVI_UPIS = write(0, 0)
_PRVI_UPIS_NAJAVE = write(3, 0)
_PRVA_NAJAVA = announce(0)
_TEZINE_KOCKICA = tuple(6**i for i in range(N_DICE))
_TABLICA: NDArray[np.int16] | None = None
_TABLICA_LOCK = Lock()


def _tablica() -> NDArray[np.int16]:
    """Bodovi za svih 7776 bacanja, izračunati pri prvom pozivu."""
    global _TABLICA
    with _TABLICA_LOCK:
        if _TABLICA is None:
            tablica = np.empty((6**N_DICE, N_ROWS), dtype=np.int16)
            for i in range(len(tablica)):
                kockice = [i // tezina % 6 + 1 for tezina in _TEZINE_KOCKICA]
                tablica[i] = [_core.score(r, kockice) for r in range(N_ROWS)]
            _TABLICA = tablica
        return _TABLICA


def write_rewards(board: NDArray[np.int16], dice: NDArray[np.uint8]) -> NDArray[np.int64]:
    """Dense nagrade praznih polja za n partija, oblik (n, 56) u redoslijedu akcija upisa."""
    indeks = ((dice.astype(np.int64) - 1) * _TEZINE_KOCKICA).sum(axis=1)
    bodovi = _tablica()[indeks, None, :]
    nagrade = np.broadcast_to(bodovi, board.shape).astype(np.int64)
    jedinice, maksimum, minimum = 0, 6, 7
    nagrade[..., maksimum : minimum + 1] = 0

    # Gornji bonus pripada upisu koji prvi podigne zbroj na barem 60.
    gornji = np.maximum(board[..., :maksimum], 0).sum(axis=-1, keepdims=True)
    nagrade[..., :maksimum] += 30 * ((gornji < 60) & (gornji + bodovi[..., :maksimum] >= 60))

    # Samo upis posljednjeg od ova tri polja može donijeti srednji dio.
    jedan, max_bodovi, min_bodovi = (board[..., r] for r in (jedinice, maksimum, minimum))
    novi_jedan, novi_max, novi_min = (bodovi[..., r] for r in (jedinice, maksimum, minimum))
    nagrade[..., jedinice] += np.where(
        (max_bodovi >= 0) & (min_bodovi >= 0),
        novi_jedan * np.maximum(max_bodovi - min_bodovi, 0),
        0,
    )
    nagrade[..., maksimum] += np.where(
        (jedan >= 0) & (min_bodovi >= 0), jedan * np.maximum(novi_max - min_bodovi, 0), 0
    )
    nagrade[..., minimum] += np.where(
        (jedan >= 0) & (max_bodovi >= 0), jedan * np.maximum(max_bodovi - novi_min, 0), 0
    )
    return nagrade.reshape(len(board), N_COLS * N_ROWS)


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

    def act_batch(
        self, obs: dict[str, NDArray[Any]], action_masks: NDArray[np.bool_]
    ) -> NDArray[np.int64]:
        """Jednoliko nasumična dopuštena akcija za svaku partiju."""
        broj_dopustenih = action_masks.sum(axis=1)
        if (broj_dopustenih == 0).any():
            raise ValueError("RandomPlayer.act_batch: nema dopuštenih akcija")
        redni_broj = self._rng.integers(broj_dopustenih)
        return (action_masks.cumsum(axis=1) > redni_broj[:, None]).argmax(axis=1).astype(np.int64)

    def reset(self) -> None:
        """Generator se namjerno NE vraća na početak."""


class GreedyPlayer:
    """Pohlepni bot koji uvijek bira upis ili prisilnu najavu."""

    def __init__(self) -> None:
        self.name = "greedy"
        self.generation: int | None = None

    def act(self, obs: dict[str, Any], action_mask: NDArray[np.bool_]) -> int:
        batch_obs = {"board": obs["board"][None], "dice": obs["dice"][None]}
        return int(self.act_batch(batch_obs, action_mask[None])[0])

    def act_batch(
        self, obs: dict[str, NDArray[Any]], action_masks: NDArray[np.bool_]
    ) -> NDArray[np.int64]:
        """Najbolji potez za svaku partiju, uz manji indeks kod izjednačenja."""
        upisi = action_masks[:, _PRVI_UPIS:_PRVA_NAJAVA]
        ima_upis = upisi.any(axis=1)
        najave = action_masks[:, _PRVA_NAJAVA:]
        if not (ima_upis | najave.any(axis=1)).all():
            raise ValueError("GreedyPlayer.act_batch: nema dopuštenih upisa ni najava")

        nagrade = write_rewards(obs["board"], obs["dice"])
        najbolji_upis = np.where(upisi, nagrade, -1).argmax(axis=1) + _PRVI_UPIS
        nagrade_najava = nagrade[:, _PRVI_UPIS_NAJAVE - _PRVI_UPIS :]
        najbolja_najava = np.where(najave, nagrade_najava, -1).argmax(axis=1) + _PRVA_NAJAVA
        return np.where(ima_upis, najbolji_upis, najbolja_najava).astype(np.int64)

    def reset(self) -> None:
        """Pohlepni bot nema stanja."""
