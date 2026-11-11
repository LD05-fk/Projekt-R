"""Testovi aplikacije `yamb watch` (CLI-02) preko Textualovog Pilota: samo tipke i ishodi.

Cijela partija ide kroz Pilot presporo, pa se do kraja dovodi preko modela (vidi
test_tui_gledanje.py). Animacije su isključene, a podaci idu u privremenu mapu.
"""

from pathlib import Path

import pytest
from textual.widgets import Static

from tests.python.cli_helpers import LosBot, odigraj_bota
from yamb_env.cli.tui.app import Ishod
from yamb_env.cli.tui.gledanje import Gledanje
from yamb_env.cli.tui.watch_app import WatchApp
from yamb_env.env import YambEnv
from yamb_env.players import load_player

VELICINA = (120, 46)


@pytest.fixture(autouse=True)
def bez_animacija(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setenv("TEXTUAL_ANIMATIONS", "none")
    monkeypatch.setenv("YAMB_DATA_DIR", str(tmp_path))


def nova_igra() -> Gledanje:
    return Gledanje(load_player("random", seed=0), "random", 42)


def igra_pred_zadnju_odluku() -> tuple[Gledanje, int]:
    """Partija odigrana preko modela do zadnje odluke, i očekivani konačni rezultat."""
    akcije, ukupno = odigraj_bota("random", 42)
    igra = nova_igra()
    for _ in range(len(akcije) - 1):
        igra.korak_bota()
    assert not igra.gotovo
    return igra, ukupno


async def test_enter_odigra_tocno_jednu_odluku() -> None:
    # očekivano stanje: prva akcija istog igrača i seeda izravno kroz okružje
    akcije, _ = odigraj_bota("random", 42)
    env = YambEnv()
    env.reset(seed=42)
    ocekivani_obs, _, _, _, _ = env.step(akcije[0])

    app = WatchApp(nova_igra(), None)
    async with app.run_test(size=VELICINA) as pilot:
        assert app.igra.zadnje == ""
        await pilot.press("enter")
        assert app.igra.zadnje != ""
        assert int(app.igra.obs["turn"]) == int(ocekivani_obs["turn"])
        assert int(app.igra.obs["roll"]) == int(ocekivani_obs["roll"])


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
    igra, ocekivano = igra_pred_zadnju_odluku()

    app = WatchApp(igra, None)
    async with app.run_test(size=VELICINA) as pilot:
        await pilot.press("enter")
        assert igra.gotovo
        await pilot.press("q")
    assert app.return_value == Ishod(42, ocekivano, "kraj")


async def test_pauza_nakon_kraja_ne_brise_poruku() -> None:
    igra, ocekivano = igra_pred_zadnju_odluku()

    # veliki delay: brojač se nikad ne okine, a P nakon kraja ne smije mijenjati poruku
    app = WatchApp(igra, 60.0)
    async with app.run_test(size=VELICINA) as pilot:
        await pilot.press("enter")
        poruka = app.query_one("#poruka", Static)
        poruka_prije = str(poruka.render())
        # poruka o zadnjem upisu (npr. neuspjela najava) ne smije prepisati poruku o kraju
        assert f"Kraj partije! Konačni rezultat: {ocekivano}" in poruka_prije
        await pilot.press("p")
        assert str(poruka.render()) == poruka_prije
