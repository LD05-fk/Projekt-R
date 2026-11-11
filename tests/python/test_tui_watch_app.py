"""Testovi aplikacije `yamb watch` (CLI-02) preko Textualovog Pilota: samo tipke i ishodi.

Cijela partija ide kroz Pilot presporo, pa se do kraja dovodi preko modela (vidi
test_tui_gledanje.py). Animacije su isključene, a podaci idu u privremenu mapu.
"""

from pathlib import Path

import pytest

from tests.python.cli_helpers import LosBot, odigraj_bota
from yamb_env.cli.tui.app import Ishod
from yamb_env.cli.tui.gledanje import Gledanje
from yamb_env.cli.tui.watch_app import WatchApp
from yamb_env.players import load_player

VELICINA = (120, 46)


@pytest.fixture(autouse=True)
def bez_animacija(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setenv("TEXTUAL_ANIMATIONS", "none")
    monkeypatch.setenv("YAMB_DATA_DIR", str(tmp_path))


def nova_igra() -> Gledanje:
    return Gledanje(load_player("random", seed=0), "random", 42)


async def test_enter_odigra_tocno_jednu_odluku() -> None:
    app = WatchApp(nova_igra(), None)
    async with app.run_test(size=VELICINA) as pilot:
        assert app.igra.zadnje == ""
        await pilot.press("enter")
        assert app.igra.zadnje != ""
        # prva odluka je bacanje (roll 1 -> 2) ili upis (turn 0 -> 1), nikad oboje
        roll = int(app.igra.obs["roll"])
        turn = int(app.igra.obs["turn"])
        assert (turn, roll) in [(0, 2), (0, 1), (1, 1)]


async def test_q_usred_partije_je_prekid() -> None:
    app = WatchApp(nova_igra(), None)
    async with app.run_test(size=VELICINA) as pilot:
        await pilot.press("enter", "q")
    assert isinstance(app.return_value, Ishod)
    assert app.return_value.seed == 42
    assert app.return_value.kako == "prekid"


async def test_nedopustena_akcija_zatvara_aplikaciju_s_greskom() -> None:
    app = WatchApp(Gledanje(LosBot(), "los", 42), None)
    async with app.run_test(size=VELICINA) as pilot:
        await pilot.press("enter")
    assert app.return_value is not None
    assert app.return_value.kako == "greska"
    assert app.greska is not None
    assert "vratio je nedopuštenu akciju 0" in app.greska


async def test_kraj_partije_pokaze_rezultat_i_q_izlazi() -> None:
    igra = nova_igra()
    # sve odluke osim zadnje odigraju se preko modela
    ocekivano = odigraj_bota("random", 42)[1]
    broj_akcija = len(odigraj_bota("random", 42)[0])
    for _ in range(broj_akcija - 1):
        igra.korak_bota()
    assert not igra.gotovo

    app = WatchApp(igra, None)
    async with app.run_test(size=VELICINA) as pilot:
        await pilot.press("enter")
        assert igra.gotovo
        await pilot.press("q")
    assert app.return_value == Ishod(42, ocekivano, "kraj")
