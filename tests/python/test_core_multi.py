"""Testovi PyO3 sloja `_core.MultiGame`; pravila i opažanja provjeravaju Rust testovi."""

from collections.abc import Callable
from typing import Any

import numpy as np
import pytest

from yamb_env import _core, constants
from yamb_env.errors import (
    GameOverError,
    IllegalActionError,
    InvalidActionError,
    InvalidConfigError,
)


def test_cijela_partija() -> None:
    partija = _core.MultiGame(2, [1, 2], True)
    generator = np.random.default_rng(3)
    zbroj_nagrada = [0, 0]
    kraj = False
    while not kraj:
        assert partija.ranks() is None
        na_potezu = partija.current_seat()
        akcija = int(generator.choice(np.flatnonzero(partija.legal_mask())))
        sjedalo, nagrada, kraj = partija.step(akcija)
        assert sjedalo == na_potezu
        zbroj_nagrada[sjedalo] += nagrada

    assert partija.is_over()
    totals = partija.totals()
    assert totals.dtype == np.int32
    assert totals.tolist() == [*zbroj_nagrada, -1, -1]
    rangovi = partija.ranks()
    assert rangovi is not None
    assert rangovi.dtype == np.uint8
    assert rangovi[2:].tolist() == [0, 0]
    assert min(rangovi[:2]) == 1

    for sjedalo in (0, 1):
        ploca = partija.board(sjedalo)
        opazanje = partija.obs_dict(sjedalo)
        np.testing.assert_array_equal(opazanje["board"], ploca)
        assert opazanje["totals"].tolist() == totals.tolist()
        assert opazanje["filled"].tolist() == [56, 56, -1, -1]
        assert (opazanje["seat"], opazanje["num_players"]) == (sjedalo, 2)
        flat = partija.obs_flat(sjedalo)
        assert flat.shape == (constants.MULTI_FLAT_OBS_DIM,)
        assert flat.dtype == np.float32
        assert ((flat >= 0) & (flat <= 1)).all()
        np.testing.assert_array_equal(flat[:56], ploca.ravel() >= 0)
        # Na kraju su sve ploče pune, pa krivo sjedalo otkriva tek rezultat.
        assert flat[164] * 2448 == pytest.approx(totals[sjedalo], abs=0.01)

    with pytest.raises(GameOverError):
        partija.step(1)


@pytest.mark.parametrize(
    ("broj_igraca", "seedovi"),
    [(1, [1]), (5, [1] * 5), (300, [1]), (2, [1, 2, 3]), (2, [1, -2])],
)
def test_neispravne_postavke(broj_igraca: int, seedovi: list[int]) -> None:
    with pytest.raises(InvalidConfigError):
        _core.MultiGame(broj_igraca, seedovi, True)


@pytest.mark.parametrize(
    ("poziv", "greska"),
    [
        (lambda p: p.step(0), IllegalActionError),
        (lambda p: p.step(102), InvalidActionError),
        (lambda p: p.step(-1), InvalidActionError),
        # Bez provjere u mostu bi nepostojeće sjedalo srušilo Rust (panic).
        (lambda p: p.obs_dict(2), InvalidConfigError),
        (lambda p: p.obs_flat(-1), InvalidConfigError),
        (lambda p: p.board(300), InvalidConfigError),
    ],
)
def test_neispravan_poziv(poziv: Callable[[Any], Any], greska: type[Exception]) -> None:
    partija = _core.MultiGame(2, [1, 2], True)
    with pytest.raises(greska):
        poziv(partija)
    assert partija.current_seat() == 0
