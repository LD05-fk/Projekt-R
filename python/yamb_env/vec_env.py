"""Vektorizirano okružje `YambVecEnv`: n partija u jednom pozivu Rust `Batch` (api/vec-env.md)."""

from typing import Any

import numpy as np
from gymnasium.spaces import Discrete, MultiDiscrete
from gymnasium.vector import AutoresetMode, VectorEnv
from gymnasium.vector.utils import batch_space
from numpy.typing import ArrayLike, NDArray

from yamb_env import _core
from yamb_env.errors import InvalidActionError, InvalidConfigError
from yamb_env.spaces import observation_space


class YambVecEnv(VectorEnv[Any, NDArray[np.uint8], NDArray[Any]]):
    """`num_envs` partija odjednom, s autoresetom u istom koraku (SAME_STEP).

    Uz `copy=False` opažanja, nagrade i polja u `info` su pogledi na interne
    buffere: vrijede samo do sljedećeg `step`, koji ih prepiše.
    """

    metadata = {"autoreset_mode": AutoresetMode.SAME_STEP}

    _b: _core.Batch | None

    def __init__(
        self,
        num_envs: int = 4096,
        *,
        sort_dice: bool = True,
        reward_mode: str = "dense",
        obs_mode: str = "dict",
        num_threads: int = 0,
        copy: bool = True,
    ) -> None:
        if reward_mode not in ("dense", "sparse"):
            raise InvalidConfigError(f"nepoznat reward_mode {reward_mode!r} (dense, sparse)")
        if obs_mode not in ("dict", "flat"):
            raise InvalidConfigError(f"nepoznat obs_mode {obs_mode!r} (dict, flat)")
        if num_envs < 1:
            raise InvalidConfigError(f"num_envs mora biti ≥ 1, dobiveno {num_envs}")
        if num_threads < 0:
            raise InvalidConfigError(f"num_threads mora biti ≥ 0, dobiveno {num_threads}")

        self.num_envs = num_envs
        self.sort_dice = sort_dice
        self.reward_mode = reward_mode
        self.obs_mode = obs_mode
        self.num_threads = num_threads
        self.copy = copy

        self.single_action_space = Discrete(102)
        self.action_space = MultiDiscrete([102] * num_envs)
        self.single_observation_space = observation_space(obs_mode)
        self.observation_space = batch_space(self.single_observation_space, num_envs)
        self._b = None

    def reset(
        self, *, seed: int | None = None, options: dict[str, Any] | None = None
    ) -> tuple[Any, dict[str, Any]]:
        """Nove partije; mjesto i dobiva seed `game_seed(seed, i)`."""
        if seed is not None and not 0 <= seed < 2**64:
            raise InvalidConfigError(f"seed mora biti u 0..2^64-1, dobiveno {seed}")
        super().reset(seed=seed)
        if seed is None:
            # kao YambEnv: self.np_random Gymnasium prvi put napravi iz np.random.SeedSequence
            seed = int(self.np_random.integers(0, 2**64, dtype=np.uint64))

        # Jedino mjesto gdje se alociraju bufferi; step ih samo ponovno puni
        self._b = _core.Batch(
            self.num_envs,
            seed,
            self.sort_dice,
            self.reward_mode,
            self.obs_mode,
            self.num_threads,
        )
        obs = self._obs(self._b.obs_buffers())
        return obs, {"action_mask": self.action_masks()}

    def step(
        self, actions: ArrayLike
    ) -> tuple[Any, NDArray[np.float32], NDArray[np.bool_], NDArray[np.bool_], dict[str, Any]]:
        """Jedan korak svih partija; završene se odmah resetiraju (SAME_STEP)."""
        assert self._b is not None, "pozovi reset() prije step()"
        a = np.asarray(actions)
        if a.shape != (self.num_envs,):
            raise InvalidActionError(
                f"akcije moraju biti oblika ({self.num_envs},), dobiveno {a.shape}"
            )
        if not np.issubdtype(a.dtype, np.integer):
            raise InvalidActionError(f"akcije moraju biti cijeli brojevi, dobiveno {a.dtype}")
        if a.min() < 0 or a.max() > 101:
            raise InvalidActionError("akcije moraju biti između 0 i 101")

        # bez kopije kad je a već uint8 i složen u memoriji redom
        self._b.step_into(np.ascontiguousarray(a, dtype=np.uint8))

        b = self._b
        t = b.terminated
        info: dict[str, Any] = {
            "action_mask": self.action_masks(),
            "final_obs": self._obs(b.final_obs_buffers()),
            "_final_obs": t.copy(),
            "final_info": {
                "total": self._kopija(b.final_totals),
                "upper_bonus_count": self._kopija(b.final_upper_bonus_count),
                "zero_count": self._kopija(b.final_zero_count),
                "announce_success": self._kopija(b.final_announce_success),
                "seed": self._kopija(b.final_seed),
            },
            "_final_info": t.copy(),
            "episode_cells": self._kopija(b.final_board),
        }
        obs = self._obs(b.obs_buffers())
        truncated = np.zeros(self.num_envs, dtype=np.bool_)  # Yamb nikad ne prekida partiju
        return obs, self._kopija(b.rewards), self._kopija(t), truncated, info

    def _kopija(self, polje: NDArray[Any]) -> NDArray[Any]:
        """Uz `copy=True` kopija polja, inače sam buffer."""
        if self.copy:
            return polje.copy()
        return polje

    def _obs(self, bufferi: Any) -> Any:
        """Opažanja iz buffera: rječnik polja ("dict") ili jedno polje ("flat")."""
        if isinstance(bufferi, dict):
            return {kljuc: self._kopija(polje) for kljuc, polje in bufferi.items()}
        return self._kopija(bufferi)

    def action_masks(self) -> NDArray[np.bool_]:
        """Maske dopuštenih akcija `bool[n, 102]`."""
        assert self._b is not None, "pozovi reset() prije action_masks()"
        out = np.empty((self.num_envs, 102), dtype=np.bool_)
        self._b.legal_masks_into(out)
        return out

    def sample_legal_actions(self) -> NDArray[np.uint8]:
        """Nasumična dopuštena akcija za svaku partiju, `uint8[n]` (za benchmark i botove)."""
        assert self._b is not None, "pozovi reset() prije sample_legal_actions()"
        out = np.empty(self.num_envs, dtype=np.uint8)
        self._b.sample_legal_into(out)
        return out

    def close_extras(self, **kwargs: Any) -> None:
        """Otpusti Rust `Batch` i njegove buffere.

        Zove ga Gymnasiumov `close()`, koji zatim postavi `closed = True`.
        """
        self._b = None
