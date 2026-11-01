"""Gymnasium okružje `YambEnv` nad Rust jezgrom (`_core.Game`), prema api/env.md."""

from typing import Any

import gymnasium
import numpy as np
from gymnasium.spaces import Discrete
from numpy.typing import NDArray

from yamb_env import _core, scoring
from yamb_env.errors import InvalidActionError, InvalidConfigError
from yamb_env.render import render_state
from yamb_env.spaces import observation_space


class YambEnv(gymnasium.Env[Any, int]):
    """Partija Yamba za jednog igrača kao Gymnasium okružje."""

    # render_fps traži check_env; vrijednost kao u Gymnasiumovim toy_text okružjima
    metadata = {"render_modes": ["ansi", "human"], "render_fps": 4}

    _game: _core.Game | None
    _akcije: bytearray
    _seed: int

    def __init__(
        self,
        *,
        sort_dice: bool = True,
        reward_mode: str = "dense",
        obs_mode: str = "dict",
        render_mode: str | None = None,
    ) -> None:
        if not isinstance(sort_dice, bool):
            raise InvalidConfigError(f"sort_dice mora biti bool, dobiveno {sort_dice!r}")
        if reward_mode not in ("dense", "sparse"):
            raise InvalidConfigError(f"nepoznat reward_mode {reward_mode!r} (dense, sparse)")
        if obs_mode not in ("dict", "flat"):
            raise InvalidConfigError(f"nepoznat obs_mode {obs_mode!r} (dict, flat)")
        if render_mode not in (None, "ansi", "human"):
            raise InvalidConfigError(f"nepoznat render_mode {render_mode!r} (None, ansi, human)")

        self.sort_dice = sort_dice
        self.reward_mode = reward_mode
        self.obs_mode = obs_mode
        self.render_mode = render_mode

        self.action_space = Discrete(102)  # type: ignore[assignment]
        self.observation_space = observation_space(obs_mode)
        self._game = None
        self._akcije = bytearray()
        self._seed = 0

    def reset(
        self, *, seed: int | None = None, options: dict[str, Any] | None = None
    ) -> tuple[Any, dict[str, Any]]:
        """Nova partija; isti `seed` uvijek daje istu partiju."""
        if seed is not None and not 0 <= seed < 2**64:
            raise InvalidConfigError(f"seed mora biti u 0..2^64-1, dobiveno {seed}")
        super().reset(seed=seed)
        if seed is None:
            # iz self.np_random (prvi put ga Gymnasium napravi iz np.random.SeedSequence), pa je
            # reset(seed=s) pa reset() deterministično, kako traži check_env
            seed = int(self.np_random.integers(0, 2**64, dtype=np.uint64))

        self._game = _core.Game(seed, self.sort_dice, self.reward_mode)

        self._seed = seed
        self._akcije.clear()
        return self._obs(), self._info()

    def _obs(self) -> Any:
        """Opažanje trenutnog stanja prema `obs_mode`."""
        assert self._game is not None
        if self.obs_mode == "dict":
            return self._game.obs_dict()
        return self._game.obs_flat()

    def observe_as(self, obs_mode: str) -> Any:
        """Opažanje trenutnog stanja u zadanom obliku, neovisno o `obs_mode` okružja."""
        assert self._game is not None
        if obs_mode == "dict":
            return self._game.obs_dict()
        if obs_mode == "flat":
            return self._game.obs_flat()
        raise InvalidConfigError(f"nepoznat obs_mode {obs_mode!r} (dict, flat)")

    def _info(self) -> dict[str, Any]:
        """Ključevi `info` koji su uvijek prisutni."""
        assert self._game is not None
        return {
            "action_mask": self._game.legal_mask(),
            "seed": self._seed,
            "total": self._game.total(),
        }

    def step(self, action: int) -> tuple[Any, float, bool, bool, dict[str, Any]]:
        """Odigraj akciju 0–101; vraća (obs, reward, terminated, False, info)."""
        assert self._game is not None
        if not isinstance(action, (int, np.integer)) or isinstance(action, bool):
            raise InvalidActionError(f"akcija {action!r} nije integer")
        if not 0 <= action <= 101:
            raise InvalidActionError(f"akcija {action} nije između 0 i 101")

        nagrada, gotovo = self._game.step(int(action))
        self._akcije.append(int(action))
        info = self._info()
        if gotovo:
            info["episode"] = self._episode()
        return self._obs(), float(nagrada), gotovo, False, info

    def _episode(self) -> dict[str, Any]:
        """Sažetak završene partije za `info["episode"]` (sprema ga `yamb eval`)."""
        assert self._game is not None
        cells = self._game.board()
        z = scoring.column_totals(cells)
        return {
            "total": self._game.total(),
            "cells": cells,
            "upper_bonus_count": int((z[:, 1] == 30).sum()),
            "zero_count": int((cells == 0).sum()),
            "announce_success": int((cells[3] > 0).sum()),
            "seed": self._seed,
            "actions": bytes(self._akcije),
        }

    def action_masks(self) -> NDArray[np.bool_]:
        """Maska dopuštenih akcija `bool[102]`, isto što i `info["action_mask"]`."""
        assert self._game is not None
        return self._game.legal_mask()

    def render(self) -> str | None:
        """Način "ansi" vraća tekst ploče, "human" ga ispisuje, `None` samo upozori."""
        if self.render_mode is None:
            gymnasium.logger.warn("render() pozvan bez render_mode")
            return None
        assert self._game is not None
        o = self._game.obs_dict()
        tekst = render_state(o["board"], o["dice"], int(o["roll"]), int(o["announced"]))
        if self.render_mode == "ansi":
            return tekst
        print(tekst)
        return None

    def close(self) -> None:
        """Nema resursa za oslobađanje."""
