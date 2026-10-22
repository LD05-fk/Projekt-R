"""Testovi PyO3 mosta yamb_env._core: greške, opažanja, seedovi i pomoćne funkcije."""

import numpy as np
import pytest

from yamb_env import _core, errors
from yamb_env.seeding import game_seed

MAX_U64 = 2**64 - 1


def nova_igra(seed: int = 42) -> _core.Game:
    return _core.Game(seed, True, "dense")


def odigraj_do_kraja(g: _core.Game) -> None:
    done = False
    while not done:
        _, done = g.step(int(np.flatnonzero(g.legal_mask())[0]))


# --- Rust greške kao Python iznimke ---


def test_illegal_action() -> None:
    g = nova_igra()
    assert not g.legal_mask()[0]
    with pytest.raises(errors.IllegalActionError) as info:
        g.step(0)
    assert isinstance(info.value, errors.YambError)
    assert info.value.code == "ILLEGAL_ACTION"


@pytest.mark.parametrize(
    "a", [-1, 102, 255, 256, -(2**63), 2**63 - 1, 2**64, 2**70, -(2**70), 1.0, "1", None]
)
def test_invalid_action(a: object) -> None:
    g = nova_igra()
    board, mask = g.board(), g.legal_mask()
    with pytest.raises(errors.InvalidActionError) as info:
        g.step(a)  # type: ignore[arg-type]
    assert isinstance(info.value, errors.YambError)
    assert info.value.code == "INVALID_ACTION"
    np.testing.assert_array_equal(g.board(), board)
    np.testing.assert_array_equal(g.legal_mask(), mask)


def test_step_accepts_numpy_int() -> None:
    g = nova_igra()
    a = np.flatnonzero(g.legal_mask())[0]
    assert g.step(a) == (0, False)


def test_game_over() -> None:
    g = nova_igra()
    odigraj_do_kraja(g)
    assert not g.legal_mask().any()
    with pytest.raises(errors.GameOverError) as info:
        g.step(1)
    assert isinstance(info.value, errors.YambError)
    assert info.value.code == "GAME_OVER"


@pytest.mark.parametrize(
    ("seed", "reward_mode"),
    [(-1, "dense"), (2**64, "dense"), (1.5, "dense"), (42, "Dense"), (42, "")],
)
def test_invalid_config(seed: object, reward_mode: str) -> None:
    with pytest.raises(errors.InvalidConfigError) as info:
        _core.Game(seed, True, reward_mode)  # type: ignore[arg-type]
    assert isinstance(info.value, errors.YambError)
    assert info.value.code == "INVALID_CONFIG"


@pytest.mark.parametrize("seed", [0, MAX_U64])
@pytest.mark.parametrize("reward_mode", ["dense", "sparse"])
def test_valid_config(seed: int, reward_mode: str) -> None:
    g = _core.Game(seed, False, reward_mode)
    assert g.legal_mask().any()


# --- nedopuštena akcija ne mijenja stanje ---


@pytest.mark.parametrize("koraka", [0, 1, 5, 40])
def test_illegal_action_keeps_state(koraka: int) -> None:
    g = nova_igra(7)
    for _ in range(koraka):
        g.step(int(np.flatnonzero(g.legal_mask())[0]))

    board, obs, mask = g.board(), g.obs_dict(), g.legal_mask()
    nedopustena = int(np.flatnonzero(~mask)[0])
    with pytest.raises(errors.IllegalActionError):
        g.step(nedopustena)

    np.testing.assert_array_equal(g.board(), board)
    np.testing.assert_array_equal(g.legal_mask(), mask)
    novi_obs = g.obs_dict()
    assert novi_obs.keys() == obs.keys()
    for kljuc, polje in obs.items():
        assert novi_obs[kljuc].dtype == polje.dtype
        np.testing.assert_array_equal(novi_obs[kljuc], polje)


def test_obs_dict_dtypes() -> None:
    obs = nova_igra().obs_dict()
    assert {k: (v.dtype, v.shape) for k, v in obs.items()} == {
        "board": (np.dtype(np.int16), (4, 14)),
        "dice": (np.dtype(np.uint8), (5,)),
        "roll": (np.dtype(np.int8), ()),
        "announced": (np.dtype(np.int8), ()),
        "turn": (np.dtype(np.int16), ()),
    }


# --- seedovi: vrijednosti izračunate s yamb_core::rng::game_seed ---


@pytest.mark.parametrize(
    ("base_seed", "i", "ocekivano"),
    [
        (0, 0, 16294208416658607535),
        (20261019, 0, 5956274182541815163),
        (20261019, 1, 12714201419439376771),
        (42, 7, 17864077645780634326),
        (2**63, 12345, 3120991922118859629),
        (MAX_U64, 0, 16490336266968443936),
        (MAX_U64, 1, 17519071339639777313),
        (MAX_U64, MAX_U64, 16294208416658607535),
    ],
)
def test_game_seed_matches_rust(base_seed: int, i: int, ocekivano: int) -> None:
    assert game_seed(base_seed, i) == ocekivano


# --- score i column_totals ---


def test_score() -> None:
    assert _core.score(9, [6, 6, 5, 5, 5]) == 35


@pytest.mark.parametrize(
    ("row", "dice"),
    [
        (-1, [1, 2, 3, 4, 5]),
        (14, [1, 2, 3, 4, 5]),
        (0, [1, 2, 3, 4]),
        (0, [1, 2, 3, 4, 5, 6]),
        (0, []),
        (0, [0, 2, 3, 4, 5]),
        (0, [1, 2, 3, 4, 7]),
        (0, [1, 2, -3, 4, 5]),
        (2**70, [1, 2, 3, 4, 5]),
        (-(2**70), [1, 2, 3, 4, 5]),
        (0, [1, 2, 3, 4, 2**70]),
        (9.0, [1, 2, 3, 4, 5]),
        (0, [1, 2, 3, 4, 5.0]),
    ],
)
def test_score_value_error(row: object, dice: list[object]) -> None:
    with pytest.raises(ValueError):
        _core.score(row, dice)  # type: ignore[arg-type]


def test_column_totals_matches_game() -> None:
    g = nova_igra()
    odigraj_do_kraja(g)
    totals = _core.column_totals(g.board())
    assert totals.dtype == np.int32
    assert totals.shape == (4, 5)
    np.testing.assert_array_equal(totals, g.column_totals())
    assert int(totals[:, 4].sum()) == g.total()


@pytest.mark.parametrize("oblik", [(3, 14), (4, 13), (14, 4), (0, 0)])
def test_column_totals_value_error(oblik: tuple[int, int]) -> None:
    with pytest.raises(ValueError):
        _core.column_totals(np.full(oblik, -1, dtype=np.int16))


@pytest.mark.parametrize(
    "board",
    [
        np.full((4, 14), -1, dtype=np.float64),
        np.full((4, 14), -1, dtype=np.int64),
        np.full((4, 14), -1, dtype=np.int32),
        np.full(56, -1, dtype=np.int16),
        np.full((1, 4, 14), -1, dtype=np.int16),
        [[-1] * 14] * 4,
        None,
    ],
    ids=["float64", "int64", "int32", "1d", "3d", "lista", "None"],
)
def test_column_totals_wrong_type_value_error(board: object) -> None:
    with pytest.raises(ValueError):
        _core.column_totals(board)  # type: ignore[arg-type]
