"""Bot `noisy`: osnovni bot (greedy/heuristic) koji s vjerojatnošću 1 − skill igra nasumično."""

from typing import Any

import numpy as np
from numpy.typing import NDArray

from yamb_env.players.base import BatchPlayer, Player
from yamb_env.players.builtin import RandomPlayer


class NoisyPlayer:
    """S vjerojatnošću `skill` potez osnove, inače nasumičan; ponovljivo za isti `seed`."""

    def __new__(cls, base: Player, skill: float, seed: int = 0) -> "NoisyPlayer":
        # Ako osnova ima act_batch, nastaje _NoisyBatch (brzi put u evaluaciji).
        klasa = cls
        if hasattr(base, "act_batch"):
            klasa = _NoisyBatch
        return super().__new__(klasa)

    def __init__(self, base: Player, skill: float, seed: int = 0) -> None:
        self.name = "noisy"
        self.generation: int | None = None  # postavlja ga load_player
        self.base = base
        self.skill = skill
        self._random = RandomPlayer(seed)  # nasumični potez, isti seed
        self._rng = np.random.Generator(np.random.PCG64(seed))  # odluka „osnova ili nasumično”

    def act(self, obs: dict[str, Any], action_mask: NDArray[np.bool_]) -> int:
        """Potez osnove s vjerojatnošću `skill`, inače nasumičan."""
        # Npr. skill = 0,7: broj iz [0, 1) manji je od 0,7 u oko 70 % poteza.
        if self._rng.random() < self.skill:
            return self.base.act(obs, action_mask)
        return self._random.act(obs, action_mask)

    def reset(self) -> None:
        """Resetira osnovu i nasumičnog bota."""
        self.base.reset()
        self._random.reset()


class _NoisyBatch(NoisyPlayer):
    """`noisy` nad osnovom koja ima `act_batch` (npr. greedy)."""

    base: BatchPlayer  # __new__ ovu klasu bira samo za takvu osnovu

    def act_batch(
        self, obs: dict[str, NDArray[Any]], action_masks: NDArray[np.bool_]
    ) -> NDArray[np.int64]:
        """Po partiji: potez osnove gdje je `rng.random(n) < skill`, inače nasumičan."""
        nasumicni = self._random.act_batch(obs, action_masks)
        igra_osnova = self._rng.random(len(action_masks)) < self.skill

        # Uz skill = 0 osnova nikad ne igra, pa se ne smije ni pozvati.
        if not igra_osnova.any():
            return nasumicni

        potezi_osnove = self.base.act_batch(obs, action_masks)
        # Za svaku partiju: potez osnove gdje je igra_osnova True, inače nasumični.
        return np.where(igra_osnova, potezi_osnove, nasumicni)
