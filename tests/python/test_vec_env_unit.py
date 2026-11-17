"""Unit testovi `YambVecEnv` i `_core.Batch` (ENV-04-BE, korak 8).

Usporedbu s n zasebnih `YambEnv` kroz stotine koraka radi ENV-04-TEST; ovdje su
oblik izlaza, SAME_STEP autoreset, greške i otpuštanje GIL-a.
"""

import threading
from typing import Any

import numpy as np
import pytest

from yamb_env import YambEnv, YambVecEnv
from yamb_env.errors import IllegalActionError, InvalidActionError, InvalidConfigError
from yamb_env.seeding import game_seed


def do_kraja_partije(env: YambVecEnv) -> tuple[Any, np.ndarray, dict[str, Any]]:
    """Igra nasumične dopuštene akcije dok neka partija ne završi; vraća zadnji korak."""
    while True:
        obs, _, terminated, _, info = env.step(env.sample_legal_actions())
        if terminated.any():
            return obs, terminated, info


# --- happy flow ---


@pytest.mark.parametrize("obs_mode", ["dict", "flat"])
def test_reset_i_step_vracaju_oblike_iz_specifikacije(obs_mode: str) -> None:
    n = 8
    env = YambVecEnv(n, obs_mode=obs_mode)
    obs, info = env.reset(seed=1)
    assert info["action_mask"].shape == (n, 102)

    obs, rewards, terminated, truncated, info = env.step(env.sample_legal_actions())

    if obs_mode == "flat":
        assert obs.shape == (n, 164)
        assert obs.dtype == np.float32
    else:
        assert obs["board"].shape == (n, 4, 14)
        assert obs["dice"].shape == (n, 5)
        assert obs["roll"].shape == (n,)
    assert rewards.dtype == np.float32
    assert rewards.shape == terminated.shape == truncated.shape == (n,)
    assert not truncated.any()
    assert info["episode_cells"].shape == (n, 4, 14)
    assert set(info["final_info"]) == {
        "total",
        "upper_bonus_count",
        "zero_count",
        "announce_success",
        "seed",
    }


def test_same_step_autoreset() -> None:
    n, base_seed = 4, 3
    env = YambVecEnv(n, obs_mode="flat")
    env.reset(seed=base_seed)

    obs, terminated, info = do_kraja_partije(env)

    i = int(np.flatnonzero(terminated)[0])
    # final_* vrijede samo za završena mjesta
    assert (info["_final_obs"] == terminated).all()
    assert (info["_final_info"] == terminated).all()
    assert info["final_info"]["seed"][i] == game_seed(base_seed, i)
    assert info["final_info"]["total"][i] > 0
    assert (info["episode_cells"][i] >= 0).all()
    assert (info["episode_cells"][~terminated] == -1).all()
    assert info["final_obs"][i].any()

    # a obs je već početak nove partije sa seedom game_seed(base_seed, i + 1·n)
    nova = YambEnv(obs_mode="flat")
    pocetak, _ = nova.reset(seed=game_seed(base_seed, i + n))
    np.testing.assert_array_equal(obs[i], pocetak)


def test_copy_false_vraca_iste_buffere() -> None:
    env = YambVecEnv(4, obs_mode="flat", copy=False)
    env.reset(seed=1)
    prvi, r1, *_ = env.step(env.sample_legal_actions())
    drugi, r2, *_ = env.step(env.sample_legal_actions())
    assert prvi is drugi
    assert r1 is r2


# --- česte greške ---


@pytest.mark.parametrize(
    "kwargs",
    [
        {"num_envs": 0},
        {"obs_mode": "x"},
        {"reward_mode": "x"},
        {"num_threads": -1},
    ],
)
def test_neispravna_postavka(kwargs: dict[str, Any]) -> None:
    with pytest.raises(InvalidConfigError):
        YambVecEnv(**{"num_envs": 4, **kwargs})


@pytest.mark.parametrize(
    "akcije",
    [
        np.zeros(3, dtype=np.int64),  # kriv oblik
        np.zeros(4, dtype=np.float32),  # nije cijeli broj
        np.array([1, 1, 102, 1]),  # izvan 0–101
        np.array([1, -1, 1, 1]),
    ],
)
def test_neispravne_akcije(akcije: np.ndarray) -> None:
    env = YambVecEnv(4)
    env.reset(seed=1)
    with pytest.raises(InvalidActionError):
        env.step(akcije)


def test_nedopustena_akcija_javlja_prvo_mjesto_i_nista_ne_mijenja() -> None:
    env = YambVecEnv(4, obs_mode="flat")
    prije, _ = env.reset(seed=1)
    akcije = env.sample_legal_actions()
    akcije[2] = 0  # akcija 0 nikad nije dopuštena
    akcije[3] = 0

    with pytest.raises(IllegalActionError) as greska:
        env.step(akcije)

    assert greska.value.index == 2
    assert env._b is not None
    np.testing.assert_array_equal(env._b.obs_buffers(), prije)


# --- GIL ---


def test_step_otpusta_gil() -> None:
    """Dok traje korak 4096 partija, druga Python dretva mora napredovati."""
    env = YambVecEnv(4096, obs_mode="flat", num_threads=1)
    env.reset(seed=1)
    assert env._b is not None

    brojac = 0
    radi = True

    def petlja() -> None:
        nonlocal brojac
        while radi:
            brojac += 1

    dretva = threading.Thread(target=petlja)
    dretva.start()
    tijekom_koraka = 0
    try:
        for _ in range(10):
            akcije = env.sample_legal_actions()
            prije = brojac
            env._b.step_into(akcije)
            # Da step_into drži GIL, druga dretva ne bi stigla povećati brojač
            tijekom_koraka += brojac - prije
    finally:
        radi = False
        dretva.join()

    assert tijekom_koraka > 0


def test_close_oznaci_okruzje_zatvorenim() -> None:
    env = YambVecEnv(4)
    env.reset(seed=1)
    env.close()
    assert env.closed
    assert env._b is None
