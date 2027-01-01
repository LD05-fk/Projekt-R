"""Testovi `replay_match`: snimka partije 2–4 igrača daje istu partiju."""

import numpy as np
import pytest

from yamb_env import _core
from yamb_env.actions import decode
from yamb_env.errors import InvalidActionError, InvalidConfigError, ReplayError
from yamb_env.replay import replay_match


def odigraj(seedovi: list[int], sort_dice: bool = True) -> tuple[_core.MultiGame, bytes, list[int]]:
    """Nasumična partija do kraja: partija, akcije i sjedalo koje je odigralo svaku od njih."""
    partija = _core.MultiGame(len(seedovi), seedovi, sort_dice)
    generator = np.random.default_rng(5)
    akcije = []
    sjedala = []
    while not partija.is_over():
        akcija = int(generator.choice(np.flatnonzero(partija.legal_mask())))
        sjedalo, _, _ = partija.step(akcija)
        akcije.append(akcija)
        sjedala.append(sjedalo)
    return partija, bytes(akcije), sjedala


@pytest.mark.parametrize(
    ("seedovi", "sort_dice"), [([1, 2], True), ([1, 2, 3], False), ([1, 2, 3, 4], True)]
)
def test_snimka_daje_istu_partiju(seedovi: list[int], sort_dice: bool) -> None:
    n = len(seedovi)
    partija, akcije, sjedala = odigraj(seedovi, sort_dice)

    okviri = replay_match(seedovi, akcije, sort_dice)

    assert len(okviri) == len(akcije) + 1
    assert okviri[0].action is None
    assert okviri[0].action_info is None
    assert [o.step for o in okviri] == list(range(len(okviri)))
    assert [o.seat for o in okviri[1:]] == sjedala
    assert [o.action for o in okviri[1:]] == list(akcije)
    assert [o.action_info for o in okviri[1:]] == [decode(a) for a in akcije]

    zadnji = okviri[-1]
    assert zadnji.boards.shape == (n, 4, 14)
    for sjedalo in range(n):
        np.testing.assert_array_equal(zadnji.boards[sjedalo], partija.board(sjedalo))
    assert zadnji.totals.tolist() == partija.totals()[:n].tolist()
    nagrade = [sum(o.reward for o in okviri if o.seat == s) for s in range(n)]
    assert nagrade == zadnji.totals.tolist()


def test_greske() -> None:
    _, akcije, _ = odigraj([1, 2])

    izmijenjene = akcije[:10] + bytes([0]) + akcije[11:]
    with pytest.raises(ReplayError, match="na indeksu 10"):
        replay_match([1, 2], izmijenjene)
    with pytest.raises(ReplayError, match=f"na indeksu {len(akcije)}"):
        replay_match([1, 2], akcije + bytes([1]))
    with pytest.raises(InvalidActionError):
        replay_match([1, 2], bytes([200]))
    with pytest.raises(InvalidConfigError):
        replay_match([1] * 5, b"")
