"""Testovi kodiranja akcija yamb_env.actions: reroll, write, announce i decode."""

import numpy as np
import pytest

from yamb_env import actions, errors
from yamb_env.actions import ActionInfo

# --- neispravni argumenti bacaju InvalidActionError ---


@pytest.mark.parametrize("mask", [0, -1, 32, 64, 101, -(2**70), 2**70])
def test_reroll_invalid(mask: int) -> None:
    with pytest.raises(errors.InvalidActionError) as info:
        actions.reroll(mask)
    assert info.value.code == "INVALID_ACTION"


@pytest.mark.parametrize(
    ("col", "row"),
    [(-1, 0), (4, 0), (0, -1), (0, 14), (-1, -1), (4, 14), (3, 14), (4, 13), (2**70, 0)],
)
def test_write_invalid(col: int, row: int) -> None:
    with pytest.raises(errors.InvalidActionError) as info:
        actions.write(col, row)
    assert info.value.code == "INVALID_ACTION"


@pytest.mark.parametrize("row", [-1, 14, 100, -(2**70)])
def test_announce_invalid(row: int) -> None:
    with pytest.raises(errors.InvalidActionError) as info:
        actions.announce(row)
    assert info.value.code == "INVALID_ACTION"


@pytest.mark.parametrize("a", [0, -1, 102, 255, -(2**70), 2**70])
def test_decode_invalid(a: int) -> None:
    with pytest.raises(errors.InvalidActionError) as info:
        actions.decode(a)
    assert info.value.code == "INVALID_ACTION"


# --- kodiranje ---


def test_examples() -> None:
    assert actions.write(2, 13) == 73
    assert actions.write(1, 13) == 59
    assert actions.write(3, 9) == 83
    assert actions.announce(0) == 88
    assert actions.announce(9) == 97


def test_reroll_is_mask() -> None:
    assert [actions.reroll(m) for m in range(1, 32)] == list(range(1, 32))


def test_write_covers_32_to_87() -> None:
    kodovi = [actions.write(c, r) for c in range(4) for r in range(14)]
    assert kodovi == list(range(32, 88))


def test_announce_covers_88_to_101() -> None:
    assert [actions.announce(r) for r in range(14)] == list(range(88, 102))


# --- decode ---


@pytest.mark.parametrize(
    ("a", "ocekivano"),
    [
        (1, ActionInfo("reroll", 1, None, None, "baci ponovno kockice 1")),
        (5, ActionInfo("reroll", 5, None, None, "baci ponovno kockice 1, 3")),
        (16, ActionInfo("reroll", 16, None, None, "baci ponovno kockice 5")),
        (31, ActionInfo("reroll", 31, None, None, "baci ponovno kockice 1, 2, 3, 4, 5")),
        (32, ActionInfo("write", None, 0, 0, "upiši 1 u dolje")),
        (59, ActionInfo("write", None, 1, 13, "upiši yamb u gore")),
        (73, ActionInfo("write", None, 2, 13, "upiši yamb u slobodni")),
        (75, ActionInfo("write", None, 3, 1, "upiši 2 u najavu")),
        (83, ActionInfo("write", None, 3, 9, "upiši tris u najavu")),
        (87, ActionInfo("write", None, 3, 13, "upiši yamb u najavu")),
        (88, ActionInfo("announce", None, None, 0, "najavi 1")),
        (97, ActionInfo("announce", None, None, 9, "najavi tris")),
        (101, ActionInfo("announce", None, None, 13, "najavi yamb")),
    ],
)
def test_decode_examples(a: int, ocekivano: ActionInfo) -> None:
    assert actions.decode(a) == ocekivano


@pytest.mark.parametrize("mask", range(1, 32))
def test_decode_reroll_roundtrip(mask: int) -> None:
    info = actions.decode(actions.reroll(mask))
    assert (info.kind, info.mask, info.col, info.row) == ("reroll", mask, None, None)
    pozicije = [int(p) for p in info.label.removeprefix("baci ponovno kockice ").split(", ")]
    assert sum(1 << (p - 1) for p in pozicije) == mask


@pytest.mark.parametrize("col", range(4))
@pytest.mark.parametrize("row", range(14))
def test_decode_write_roundtrip(col: int, row: int) -> None:
    info = actions.decode(actions.write(col, row))
    assert (info.kind, info.mask, info.col, info.row) == ("write", None, col, row)
    assert info.label == f"upiši {actions.RETCI[row]} u {actions.STUPCI[col]}"


@pytest.mark.parametrize("row", range(14))
def test_decode_announce_roundtrip(row: int) -> None:
    info = actions.decode(actions.announce(row))
    assert (info.kind, info.mask, info.col, info.row) == ("announce", None, None, row)
    assert info.label == f"najavi {actions.RETCI[row]}"


def test_decode_types_are_int() -> None:
    info = actions.decode(73)
    assert type(info.col) is int
    assert type(info.row) is int


@pytest.mark.parametrize("a", [np.int64(73), np.uint8(73), np.int32(73)])
def test_decode_numpy_int_gives_python_int(a: object) -> None:
    info = actions.decode(a)  # type: ignore[arg-type]
    assert info == actions.decode(73)
    assert type(info.col) is int
    assert type(info.row) is int


def test_numpy_int_arguments() -> None:
    assert type(actions.reroll(np.int64(5))) is int  # type: ignore[arg-type]
    assert actions.write(np.int64(2), np.uint8(13)) == 73  # type: ignore[arg-type]
    assert type(actions.announce(np.int8(9))) is int  # type: ignore[arg-type]


@pytest.mark.parametrize("x", [1.0, 1.5, "1", None, np.float64(1.0)])
def test_non_integer_invalid(x: object) -> None:
    for poziv in (
        lambda: actions.reroll(x),  # type: ignore[arg-type]
        lambda: actions.write(x, 0),  # type: ignore[arg-type]
        lambda: actions.write(0, x),  # type: ignore[arg-type]
        lambda: actions.announce(x),  # type: ignore[arg-type]
        lambda: actions.decode(x),  # type: ignore[arg-type]
    ):
        with pytest.raises(errors.InvalidActionError):
            poziv()


def test_action_info_frozen() -> None:
    info = actions.decode(73)
    with pytest.raises(AttributeError):
        info.row = 0  # type: ignore[misc]
