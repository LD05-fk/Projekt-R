"""Testovi modela gledanja partije (CLI-02): bez Textuala, cijela partija je brza."""

import pytest

from tests.python.cli_helpers import LosBot, odigraj_bota
from yamb_env.cli.tui.gledanje import Gledanje
from yamb_env.errors import IllegalActionError
from yamb_env.players import load_player


def test_cijela_partija_bota_slaze_se_s_okruzenjem() -> None:
    """56 upisa i isti rezultat kao isti igrač izravno kroz YambEnv."""
    gledanje = Gledanje(load_player("random", seed=0), "random", 42)
    upisa = 0
    while not gledanje.gotovo:
        gledanje.korak_bota()
        if gledanje.zadnje.startswith("upisao "):
            upisa += 1
    assert upisa == 56
    assert gledanje.ukupno() == odigraj_bota("random", 42)[1]


def test_nedopustena_akcija_baca_gresku_i_ne_mijenja_stanje() -> None:
    gledanje = Gledanje(LosBot(), "los", 42)
    obs_prije = gledanje.obs
    with pytest.raises(IllegalActionError) as info:
        gledanje.korak_bota()
    assert str(info.value) == "Igrač los vratio je nedopuštenu akciju 0 u potezu 1."
    assert gledanje.obs is obs_prije
    assert gledanje.zadnje == ""


def test_kursor_stoji_na_polju_zadnjeg_upisa() -> None:
    gledanje = Gledanje(load_player("random", seed=0), "random", 42)
    upis = None
    while upis is None:
        upis = gledanje.korak_bota()
    assert gledanje.kursor == (upis.stupac, upis.redak)
