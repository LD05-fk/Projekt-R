"""Unit testovi `YambEnv`, `scoring` i `render_state` (ENV-03-BE, korak 8).

Partije se igraju nasumičnim dopuštenim akcijama (`np.random.default_rng(seed)`), pa su
testovi deterministički. Zbrojevi u `info["episode"]` i `scoring` provjeravaju se i prema
neovisnoj referenci `tests/reference/yamb_ref.py`.
"""

import itertools
import re
from typing import Any

import gymnasium
import numpy as np
import pytest
from numpy.typing import NDArray

import yamb_ref
from yamb_env import _core, errors, scoring
from yamb_env.env import YambEnv
from yamb_env.render import KRATKI_STUPCI, RETCI, STUPCI, render_state

SEEDOVI = [0, 1, 42, 2**64 - 1]
PRAZNA = np.full((4, 14), -1, dtype=np.int16)


def odigraj(env: YambEnv, seed: int, akcije_seed: int = 0) -> tuple[list[float], dict[str, Any]]:
    """Odigra cijelu partiju nasumičnim dopuštenim akcijama; vraća nagrade i zadnji `info`."""
    rng = np.random.default_rng(akcije_seed)
    _, info = env.reset(seed=seed)
    nagrade = []
    gotovo = False
    while not gotovo:
        a = rng.choice(np.flatnonzero(info["action_mask"]))
        _, r, gotovo, truncated, info = env.step(int(a))
        assert truncated is False
        nagrade.append(r)
    return nagrade, info


def puna_ploca(seed: int = 42) -> NDArray[np.int16]:
    env = YambEnv()
    _, info = odigraj(env, seed)
    cells: NDArray[np.int16] = info["episode"]["cells"]
    return cells


def stupci_retka(tekst: str, oznaka: str) -> list[str]:
    """Sadržaj 4 ćelije retka s oznakom `oznaka` iz punog prikaza (bez okvira i razmaka)."""
    for linija in tekst.splitlines():
        dijelovi = linija.split("│")
        if len(dijelovi) == 7 and dijelovi[1].strip() == oznaka:
            return [d.strip() for d in dijelovi[2:6]]
    raise AssertionError(f"nema retka {oznaka!r}")


# --- konstruktor ---


@pytest.mark.parametrize(
    "kwargs",
    [
        {"sort_dice": 1},
        {"sort_dice": "True"},
        {"sort_dice": None},
        {"reward_mode": "Dense"},
        {"reward_mode": ""},
        {"obs_mode": "box"},
        {"render_mode": "rgb_array"},
        {"render_mode": ""},
    ],
)
def test_kriva_postavka(kwargs: dict[str, Any]) -> None:
    with pytest.raises(errors.InvalidConfigError) as info:
        YambEnv(**kwargs)
    assert info.value.code == "INVALID_CONFIG"


@pytest.mark.parametrize(
    ("sort_dice", "reward_mode", "obs_mode", "render_mode"),
    list(
        itertools.product(
            [True, False], ["dense", "sparse"], ["dict", "flat"], [None, "ansi", "human"]
        )
    ),
)
def test_ispravna_postavka(
    sort_dice: bool, reward_mode: str, obs_mode: str, render_mode: str | None
) -> None:
    env = YambEnv(
        sort_dice=sort_dice, reward_mode=reward_mode, obs_mode=obs_mode, render_mode=render_mode
    )
    assert env.action_space == gymnasium.spaces.Discrete(102)
    obs, info = env.reset(seed=7)
    assert env.observation_space.contains(obs)
    assert set(info) == {"action_mask", "seed", "total"}


def test_registracija() -> None:
    env = gymnasium.make("Yamb-v1")
    assert isinstance(env.unwrapped, YambEnv)


# --- reset ---


@pytest.mark.parametrize("seed", [-1, 2**64, -(2**70)])
def test_seed_izvan_raspona(seed: int) -> None:
    with pytest.raises(errors.InvalidConfigError):
        YambEnv().reset(seed=seed)


@pytest.mark.parametrize("seed", SEEDOVI)
def test_isti_seed_isto_pocetno_stanje(seed: int) -> None:
    obs1, info1 = YambEnv().reset(seed=seed)
    obs2, info2 = YambEnv().reset(seed=seed)
    for k in obs1:
        np.testing.assert_array_equal(obs1[k], obs2[k])
    np.testing.assert_array_equal(info1["action_mask"], info2["action_mask"])
    assert info1["seed"] == seed


def test_reset_bez_seeda() -> None:
    _, info = YambEnv().reset()
    assert isinstance(info["seed"], int)
    assert 0 <= info["seed"] < 2**64


def test_reset_brise_zapisane_akcije() -> None:
    env = YambEnv()
    odigraj(env, 1)
    _, info = odigraj(env, 2)
    _, prvi = odigraj(YambEnv(), 2)
    assert info["episode"]["actions"] == prvi["episode"]["actions"]


# --- step: greške ---


@pytest.mark.parametrize("a", [-1, 102, 255, 2**64, 1.0, "1", None, True, np.float64(1)])
def test_kriva_akcija(a: Any) -> None:
    env = YambEnv()
    obs, info = env.reset(seed=42)
    with pytest.raises(errors.InvalidActionError) as e:
        env.step(a)
    assert e.value.code == "INVALID_ACTION"
    np.testing.assert_array_equal(env.action_masks(), info["action_mask"])
    np.testing.assert_array_equal(env._obs()["board"], obs["board"])


def test_numpy_akcija() -> None:
    env = YambEnv()
    _, info = env.reset(seed=42)
    a = np.flatnonzero(info["action_mask"])[0]
    for tip in (np.int64, np.int32, np.uint8):
        env.reset(seed=42)
        env.step(tip(a))  # type: ignore[arg-type]


@pytest.mark.parametrize("seed", SEEDOVI)
def test_nedopustena_akcija_ne_mijenja_stanje(seed: int) -> None:
    env = YambEnv()
    obs, info = env.reset(seed=seed)
    nedopustene = np.flatnonzero(~info["action_mask"])
    assert 0 in nedopustene
    for a in nedopustene[:5]:
        with pytest.raises(errors.IllegalActionError) as e:
            env.step(int(a))
        assert e.value.code == "ILLEGAL_ACTION"
    poslije = env._obs()
    for k in obs:
        np.testing.assert_array_equal(poslije[k], obs[k])
    np.testing.assert_array_equal(env.action_masks(), info["action_mask"])
    assert len(env._akcije) == 0


def test_korak_nakon_kraja() -> None:
    env = YambEnv()
    _, info = odigraj(env, 42)
    n = len(info["episode"]["actions"])
    with pytest.raises(errors.GameOverError) as e:
        env.step(1)
    assert e.value.code == "GAME_OVER"
    assert len(env._akcije) == n


# --- step: nagrade, info i snimka ---


@pytest.mark.parametrize("seed", SEEDOVI)
def test_dense_zbroj_nagrada_je_rezultat(seed: int) -> None:
    nagrade, info = odigraj(YambEnv(reward_mode="dense"), seed)
    assert all(isinstance(r, float) for r in nagrade)
    assert sum(nagrade) == info["episode"]["total"] == info["total"]


@pytest.mark.parametrize("seed", SEEDOVI)
def test_sparse_nagrada_samo_na_kraju(seed: int) -> None:
    nagrade, info = odigraj(YambEnv(reward_mode="sparse"), seed)
    assert all(r == 0.0 for r in nagrade[:-1])
    assert nagrade[-1] == info["episode"]["total"]


@pytest.mark.parametrize("obs_mode", ["dict", "flat"])
def test_opazanja_u_prostoru(obs_mode: str) -> None:
    env = YambEnv(obs_mode=obs_mode)
    rng = np.random.default_rng(3)
    obs, info = env.reset(seed=3)
    gotovo = False
    while not gotovo:
        assert env.observation_space.contains(obs)
        np.testing.assert_array_equal(env.action_masks(), info["action_mask"])
        assert "episode" not in info
        obs, _, gotovo, _, info = env.step(int(rng.choice(np.flatnonzero(info["action_mask"]))))
    assert env.observation_space.contains(obs)


@pytest.mark.parametrize("seed", SEEDOVI)
def test_episode(seed: int) -> None:
    nagrade, info = odigraj(YambEnv(), seed, akcije_seed=seed % 1000)
    ep = info["episode"]
    assert set(ep) == {
        "total",
        "cells",
        "upper_bonus_count",
        "zero_count",
        "announce_success",
        "seed",
        "actions",
    }
    cells = ep["cells"]
    assert cells.dtype == np.int16 and cells.shape == (4, 14)
    assert (cells >= 0).all()
    z = yamb_ref.column_totals(cells.tolist())
    assert ep["total"] == yamb_ref.total(cells.tolist())
    assert ep["upper_bonus_count"] == sum(1 for c in range(4) if z[c, 1] == 30)
    assert ep["zero_count"] == sum(1 for v in cells.flat if v == 0)
    assert ep["announce_success"] == sum(1 for v in cells[3] if v > 0)
    assert ep["seed"] == seed
    assert isinstance(ep["actions"], bytes)
    assert len(ep["actions"]) == len(nagrade)


def test_snimka_ne_broji_neuspjele_korake() -> None:
    env = YambEnv()
    rng = np.random.default_rng(0)
    _, info = env.reset(seed=5)
    uspjesni = 0
    gotovo = False
    while not gotovo:
        with pytest.raises(errors.IllegalActionError):
            env.step(0)
        _, _, gotovo, _, info = env.step(int(rng.choice(np.flatnonzero(info["action_mask"]))))
        uspjesni += 1
    assert len(info["episode"]["actions"]) == uspjesni


@pytest.mark.parametrize("seed", SEEDOVI)
@pytest.mark.parametrize("sort_dice", [True, False])
def test_snimka_reproducira_partiju(seed: int, sort_dice: bool) -> None:
    _, info = odigraj(YambEnv(sort_dice=sort_dice), seed, akcije_seed=7)
    ep = info["episode"]

    env = YambEnv(sort_dice=sort_dice)
    env.reset(seed=ep["seed"])
    for a in ep["actions"]:
        _, _, gotovo, _, info2 = env.step(a)
    assert gotovo
    assert info2["episode"]["total"] == ep["total"]
    np.testing.assert_array_equal(info2["episode"]["cells"], ep["cells"])
    assert info2["episode"]["actions"] == ep["actions"]


# --- render ---


def test_render_ansi() -> None:
    env = YambEnv(render_mode="ansi")
    env.reset(seed=1)
    o = env._obs()
    tekst = env.render()
    assert tekst == render_state(o["board"], o["dice"], int(o["roll"]), int(o["announced"]))


def test_render_human(capsys: pytest.CaptureFixture[str]) -> None:
    env = YambEnv(render_mode="human")
    env.reset(seed=1)
    assert env.render() is None
    assert "UKUPNO: 0" in capsys.readouterr().out


def test_render_bez_nacina() -> None:
    env = YambEnv()
    env.reset(seed=1)
    with pytest.warns(UserWarning):
        assert env.render() is None


# --- render_state ---


def test_prazna_ploca() -> None:
    tekst = render_state(PRAZNA, [1, 3, 3, 5, 6], 1, -1)
    for oznaka in (*RETCI, *STUPCI, "zbroj 1–6", "bonus", "srednji", "zbroj donji", "ukupno"):
        assert oznaka in tekst
    for r in RETCI:
        assert stupci_retka(tekst, r) == ["", "", "", ""]
    for zbroj in ("zbroj 1–6", "bonus", "srednji", "zbroj donji", "ukupno"):
        assert stupci_retka(tekst, zbroj) == ["0", "0", "0", "0"]
    linije = tekst.splitlines()
    assert linije[-4:] == ["UKUPNO: 0", "kockice: 1 3 3 5 6", "bacanje 1/3", "najava: —"]


@pytest.mark.parametrize("seed", [1, 42])
def test_puna_ploca(seed: int) -> None:
    cells = puna_ploca(seed)
    z = yamb_ref.column_totals(cells.tolist())
    tekst = render_state(cells, [2, 2, 4, 4, 6], 3, 9)
    for r, oznaka in enumerate(RETCI):
        assert stupci_retka(tekst, oznaka) == [str(int(cells[c, r])) for c in range(4)]
    for k, oznaka in enumerate(("zbroj 1–6", "bonus", "srednji", "zbroj donji", "ukupno")):
        assert stupci_retka(tekst, oznaka) == [str(int(z[c, k])) for c in range(4)]
    assert f"UKUPNO: {int(z[:, 4].sum())}" in tekst
    assert "bacanje 3/3" in tekst
    assert "najava: tris" in tekst


@pytest.mark.parametrize(("col", "row"), [(0, 0), (1, 13), (2, 6), (3, 9)])
def test_highlight(col: int, row: int) -> None:
    cells = puna_ploca()
    tekst = render_state(cells, [1, 1, 1, 1, 1], 1, -1, highlight=(col, row))
    assert tekst.count("*") == 1
    celije = stupci_retka(tekst, RETCI[row])
    assert celije[col] == f"*{cells[col, row]}"


def test_highlight_praznog_polja() -> None:
    tekst = render_state(PRAZNA, [1, 1, 1, 1, 1], 1, -1, highlight=(2, 4))
    assert stupci_retka(tekst, RETCI[4]) == ["", "", "*", ""]


def test_bez_statusa() -> None:
    cells = puna_ploca()
    s_statusom = render_state(cells, [1, 2, 3, 4, 5], 2, 9, highlight=(0, 0))
    bez_statusa = render_state(cells, [1, 2, 3, 4, 5], 2, 9, highlight=(0, 0), status=False)
    # isti tekst do retka UKUPNO, a bez zadnja tri retka (kockice, bacanje, najava)
    assert bez_statusa.splitlines() == s_statusom.splitlines()[:-3]
    assert bez_statusa.splitlines()[-1].startswith("UKUPNO: ")


@pytest.mark.parametrize("compact", [False, True])
def test_bez_ansi_kodova(compact: bool) -> None:
    tekst = render_state(puna_ploca(), [1, 2, 3, 4, 5], 2, 3, highlight=(0, 0), compact=compact)
    assert not re.search(r"\x1b|\033", tekst)


@pytest.mark.parametrize("ploca", [PRAZNA, puna_ploca(1), puna_ploca(42)])
def test_compact(ploca: NDArray[np.int16]) -> None:
    tekst = render_state(ploca, [1, 2, 3, 4, 5], 2, 3, highlight=(3, 13), compact=True)
    linije = tekst.splitlines()
    assert max(len(linija) for linija in linije) <= 38
    assert linije[0].split() == list(KRATKI_STUPCI)
    assert "kockice" not in tekst and "najava" not in tekst
    z = yamb_ref.column_totals(ploca.tolist())
    assert linije[-1].split() == ["ukupno", *(str(int(v)) for v in z[:, 4])]


# --- scoring ---


@pytest.mark.parametrize("ploca", [PRAZNA, puna_ploca(1), puna_ploca(42)])
def test_column_totals(ploca: NDArray[np.int16]) -> None:
    z = scoring.column_totals(ploca)
    assert z.dtype == np.int32 and z.shape == (4, 5)
    np.testing.assert_array_equal(z, _core.column_totals(ploca))
    np.testing.assert_array_equal(z, yamb_ref.column_totals(ploca.tolist()))


def test_column_totals_prima_listu_i_int64() -> None:
    ploca = puna_ploca()
    ocekivano = _core.column_totals(ploca)
    np.testing.assert_array_equal(scoring.column_totals(ploca.tolist()), ocekivano)
    np.testing.assert_array_equal(scoring.column_totals(ploca.astype(np.int64)), ocekivano)


@pytest.mark.parametrize("oblik", [(14, 4), (4, 13), (56,), (1, 4, 14), ()])
def test_column_totals_krivi_oblik(oblik: tuple[int, ...]) -> None:
    with pytest.raises(ValueError, match="oblika"):
        scoring.column_totals(np.full(oblik, -1))


def test_score() -> None:
    for dice in itertools.combinations_with_replacement(range(1, 7), 5):
        for row in range(14):
            assert scoring.score(row, dice) == _core.score(row, list(dice))
    kockice = np.array([6, 6, 6, 6, 6])
    assert scoring.score(13, kockice) == _core.score(13, [6] * 5)  # type: ignore[arg-type]
