"""Testovi aplikacije sučelja v2 (CLI-01-FE2) preko Textualovog Pilota.

Aplikacija se pokreće bez terminala (`run_test`, veličina 120 × 46), tipke i miš šalje Pilot, a
stanje se provjerava preko `app.igra` (model) i `app.return_value` (Ishod). Animacije su
isključene da testovi budu brzi i određeni.
"""

from pathlib import Path
from typing import Any

import numpy as np
import pytest
from textual.widgets import Static

from yamb_env.actions import decode
from yamb_env.cli.tui import raspored
from yamb_env.cli.tui.app import Ishod, PomocScreen, YambApp
from yamb_env.cli.tui.kockice import Kockice
from yamb_env.cli.tui.kraj import KrajScreen
from yamb_env.cli.tui.model import Igra, Upis
from yamb_env.cli.tui.ploca import Ploca
from yamb_env.cli.tui.podaci import (
    ANONIMNO,
    Postavke,
    Rekord,
    spremi_postavke,
    ucitaj_postavke,
    ucitaj_rekorde,
)
from yamb_env.cli.tui.tutorial import TutorialScreen, stranica
from yamb_env.cli.tui.yamb_efekt import YambEfektScreen
from yamb_env.env import YambEnv
from yamb_env.render import RETCI

VELICINA = (120, 46)


@pytest.fixture(autouse=True)
def bez_animacija(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setenv("TEXTUAL_ANIMATIONS", "none")
    # rekordi i postavke idu u privremenu mapu, ne u pravu mapu podataka
    monkeypatch.setenv("YAMB_DATA_DIR", str(tmp_path))
    (tmp_path / "postavke.json").write_text('{"verzija": 1, "tutorial_viden": true}')


def pomak_polja(c: int, y_polja: int = 0) -> tuple[int, int]:
    """Pomak (x, y) unutar Ploce za sredinu polja u stupcu `c` (y_polja = prvi redak polja)."""
    x = raspored.OZNAKA + 2 + c * (raspored.STUPAC + 1) + 2
    return (x, y_polja)


def y_polja(redak: int) -> int:
    """Y prvog retka polja `redak` unutar Ploce, prema istom rasporedu kao crtanje."""
    y = 0
    for vrsta, indeks in raspored.redci_ploce():
        if vrsta == "polje" and indeks == redak:
            return y
        if vrsta == "polje":
            y += raspored.VISINA_POLJA
        else:
            y += 1
    raise AssertionError(f"nema polja {redak}")


def tipke_za_pomak(od: tuple[int, int], do: tuple[int, int]) -> list[str]:
    """Strelice koje kursor pomiču s polja `od` na polje `do` (stupac, redak)."""
    tipke = []
    dx = do[0] - od[0]
    dy = do[1] - od[1]
    if dx > 0:
        tipke += ["right"] * dx
    else:
        tipke += ["left"] * -dx
    if dy > 0:
        tipke += ["down"] * dy
    else:
        tipke += ["up"] * -dy
    return tipke


def tipke_za_akciju(akcija: int, kursor: tuple[int, int]) -> list[str]:
    """Tipke koje u sučelju izvode akciju iz YambEnv, uz kursor na polju `kursor`."""
    d = decode(akcija)
    if d.kind == "reroll":
        assert d.mask is not None
        tipke = []
        for i in range(5):
            # bit i maske je 1 ako se kockica i baca; zadržane su one s bitom 0
            if (d.mask & (1 << i)) == 0:
                tipke.append(str(i + 1))
        tipke.append("space")
        return tipke

    assert d.row is not None
    if d.kind == "announce":
        # N najavljuje redak pod kursorom, u bilo kojem stupcu
        return tipke_za_pomak(kursor, (kursor[0], d.row)) + ["n"]

    assert d.col is not None
    return tipke_za_pomak(kursor, (d.col, d.row)) + ["enter"]


def igra_u_envu(seed: int, nasumicno: bool) -> tuple[list[int], int]:
    """Akcije partije u čistom YambEnv i njezin konačni rezultat."""
    env = YambEnv()
    _, info = env.reset(seed=seed)
    rng = np.random.default_rng(seed)
    akcije = []
    gotovo = False
    while not gotovo:
        dopustene = np.flatnonzero(info["action_mask"])
        if nasumicno:
            akcija = int(rng.choice(dopustene))
        else:
            akcija = int(dopustene[0])
        akcije.append(akcija)
        _, _, gotovo, _, info = env.step(akcija)
    return akcije, int(info["episode"]["total"])


# --- kursor i upis tipkama ---


async def test_strelice_pomicu_kursor() -> None:
    """right i down pomiču kursor (početak je slobodna·1)."""
    app = YambApp(42, False)
    async with app.run_test(size=VELICINA) as pilot:
        assert app.igra.kursor == (2, 0)
        await pilot.press("right")
        assert app.igra.kursor == (3, 0)
        await pilot.press("down")
        assert app.igra.kursor == (3, 1)
        await pilot.press("left", "left", "up")
        assert app.igra.kursor == (1, 0)


async def test_enter_upisuje_u_polje_pod_kursorom() -> None:
    """Enter na slobodna·1 upisuje bodove i otvara novi potez."""
    app = YambApp(42, False)
    async with app.run_test(size=VELICINA) as pilot:
        await pilot.press("enter")
        assert int(app.igra.obs["board"][2, 0]) != -1
        assert int(app.igra.obs["turn"]) == 1
        assert app.igra.zadnje.startswith("upisao ")


# --- zadržavanje i bacanje ---


@pytest.mark.parametrize("tipka", ["space", "r"])
async def test_brojevi_zadrze_kockice_a_tipka_baca_ostale(tipka: str) -> None:
    """1, 2 i space (ili r): kockice 1 i 2 ostaju, ostale se bacaju (drugo bacanje)."""
    app = YambApp(42, True)
    async with app.run_test(size=VELICINA) as pilot:
        prije = app.igra.kockice()
        await pilot.press("1", "2")
        assert app.igra.zadrzane == [True, True, False, False, False]
        await pilot.press(tipka)
        assert app.igra.zadrzane == [False] * 5
        assert int(app.igra.obs["roll"]) == 2
        assert app.igra.kockice()[:2] == prije[:2]
        assert [int(x) for x in app.igra.obs["dice"]] == app.igra.kockice()
        assert app.igra.zadnje.startswith(f"zadržao {prije[0]},{prije[1]} · bacio 3 kockice")


async def test_n_najavljuje_redak_pod_kursorom() -> None:
    app = YambApp(42, False)
    async with app.run_test(size=VELICINA) as pilot:
        await pilot.press(*(["down"] * 9), "n")
        assert int(app.igra.obs["announced"]) == 9


# --- miš: ploča ---


async def test_hover_pomice_kursor() -> None:
    """Pomak miša na polje (dolje, 3) pomiče kursor na to polje."""
    app = YambApp(42, False)
    async with app.run_test(size=VELICINA) as pilot:
        await pilot.hover(Ploca, offset=pomak_polja(0, y_polja(2)))
        await pilot.pause()
        assert app.igra.kursor == (0, 2)
        await pilot.hover(Ploca, offset=pomak_polja(3, y_polja(9) + 1))
        await pilot.pause()
        assert app.igra.kursor == (3, 9)


async def test_klik_na_polje_upisuje() -> None:
    """Klik na slobodna·1 pomiče kursor i upisuje (kao Enter)."""
    app = YambApp(42, False)
    async with app.run_test(size=VELICINA) as pilot:
        await pilot.press("right")
        await pilot.click(Ploca, offset=pomak_polja(2, y_polja(0)))
        await pilot.pause()
        assert int(app.igra.obs["board"][2, 0]) != -1
        assert int(app.igra.obs["turn"]) == 1


async def test_klik_izvan_polja_nista_ne_mijenja() -> None:
    """Klik na oznaku retka ili na zbroj nije polje: ništa se ne upisuje."""
    app = YambApp(42, False)
    async with app.run_test(size=VELICINA) as pilot:
        await pilot.click(Ploca, offset=(3, y_polja(0)))
        await pilot.pause()
        assert app.igra.kursor == (2, 0)
        assert int(app.igra.obs["turn"]) == 0


# --- miš: kockice ---


async def test_klik_na_kockicu_zadrzi_je() -> None:
    """Klik na treću kockicu je zadrži; drugi klik je pusti."""
    app = YambApp(42, False)
    async with app.run_test(size=VELICINA) as pilot:
        # kockica i zauzima stupce [10 i, 10 i + 8]; sredina je 10 i + 4
        await pilot.click(Kockice, offset=(24, 3))
        await pilot.pause()
        assert app.igra.zadrzane == [False, False, True, False, False]
        await pilot.click(Kockice, offset=(24, 3))
        await pilot.pause()
        assert app.igra.zadrzane == [False] * 5


async def test_klik_u_razmak_izmedu_kockica_nista_ne_mijenja() -> None:
    """Razmak između kockica je stupac x % 10 == 9; klik na njega ne smije ništa zadržati."""
    app = YambApp(42, False)
    async with app.run_test(size=VELICINA) as pilot:
        await pilot.click(Kockice, offset=(9, 3))
        await pilot.pause()
        assert app.igra.zadrzane == [False] * 5
        await pilot.click(Kockice, offset=(19, 3))
        await pilot.pause()
        assert app.igra.zadrzane == [False] * 5


async def test_klik_na_gumb_baci_baca() -> None:
    app = YambApp(42, False)
    async with app.run_test(size=VELICINA) as pilot:
        await pilot.click(Kockice, offset=(3, 7))
        await pilot.pause()
        assert int(app.igra.obs["roll"]) == 2


# --- redak naredbi ---


async def test_dvotocka_otvara_redak_i_naredba_se_izvrsi() -> None:
    """`:` otvara redak, `z 1 2 3` + Enter zadrži 1–3 i baci ostale, redak se zatvori."""
    app = YambApp(42, True)
    async with app.run_test(size=VELICINA) as pilot:
        prije = app.igra.kockice()
        await pilot.press("colon")
        assert app.screen.has_class("-naredba")
        await pilot.press("z", "space", "1", "space", "2", "space", "3", "enter")
        assert not app.screen.has_class("-naredba")
        assert int(app.igra.obs["roll"]) == 2
        assert app.igra.kockice()[:3] == prije[:3]
        assert app.igra.zadnje.startswith("zadržao ")
        assert "bacio 2 kockice" in app.igra.zadnje


async def test_naredba_s_greskom_pokazuje_poruku() -> None:
    app = YambApp(42, False)
    async with app.run_test(size=VELICINA) as pilot:
        await pilot.press("colon", "x", "enter")
        poruka = app.query_one("#poruka")
        assert "Nepoznata naredba „x”. Upiši ? za pomoć." in str(poruka.render())
        assert int(app.igra.obs["roll"]) == 1


async def test_escape_zatvara_redak_bez_naredbe() -> None:
    """Esc zatvara redak naredbi; ništa se ne izvršava, a tipke opet pomiču kursor."""
    app = YambApp(42, False)
    async with app.run_test(size=VELICINA) as pilot:
        await pilot.press("colon", "z", "space", "1", "escape")
        assert not app.screen.has_class("-naredba")
        assert int(app.igra.obs["roll"]) == 1
        assert app.igra.zadnje == ""
        await pilot.press("right")
        assert app.igra.kursor == (3, 0)


async def test_naredba_q_u_retku_prekida_partiju() -> None:
    app = YambApp(42, False)
    async with app.run_test(size=VELICINA) as pilot:
        await pilot.press("colon", "q", "enter")
        assert isinstance(app.screen, KrajScreen)
        await pilot.press("q")
    assert app.return_value == Ishod(app.igra.seed, 0, "prekid")


# --- tutorial ---


@pytest.mark.parametrize(
    "tipke",
    [["escape"], ["right", "right", "enter"]],
    ids=["esc", "zadnji_ekran"],
)
async def test_prvi_start_pokaze_tutorial_i_zapamti_da_je_viden(tipke: list[str]) -> None:
    """Zatvaranje na oba načina zapiše `tutorial_viden`, a ostale postavke ostaju."""
    spremi_postavke(Postavke(zadnje_ime="ANA"))
    app = YambApp(42, False)
    async with app.run_test(size=VELICINA) as pilot:
        assert isinstance(app.screen, TutorialScreen)
        await pilot.press(*tipke)
        assert not isinstance(app.screen, TutorialScreen)
    postavke, _ = ucitaj_postavke()
    assert postavke == Postavke(zadnje_ime="ANA", tutorial_viden=True)


async def test_navigacija_kroz_ekrane_tutoriala() -> None:
    """`--tutorial` otvara i viđen tutorial; ← ne ide ispod prvog, klik na zadnjem zatvara."""
    app = YambApp(42, False, tutorial=True)
    async with app.run_test(size=VELICINA) as pilot:
        assert isinstance(app.screen, TutorialScreen)
        tekst = app.screen.query_one("#tutorial", Static)
        for tipka, ekran in [("left", 0), ("right", 1), ("enter", 2), ("left", 1), ("space", 2)]:
            await pilot.press(tipka)
            assert tekst.content == stranica(ekran)
        await pilot.click()
        assert not isinstance(app.screen, TutorialScreen)


async def test_tipke_u_tutorialu_ne_diraju_igru() -> None:
    """T otvara tutorial usred igre, a tipke igre ne prolaze do ploče ni do drugog tutoriala."""
    app = YambApp(42, False)
    async with app.run_test(size=VELICINA) as pilot:
        await pilot.press("1", "t")
        assert isinstance(app.screen, TutorialScreen)
        await pilot.press("2", "n", "q", "t", "enter", "enter", "enter")
        assert not isinstance(app.screen, TutorialScreen)
        assert app.igra.zadrzane == [True, False, False, False, False]
        assert int(app.igra.obs["turn"]) == 0
        assert int(app.igra.obs["roll"]) == 1


@pytest.mark.parametrize(
    ("i", "naslov", "tocke", "akcija"),
    [
        (0, "1/3 · KOCKICE", "● ○ ○", "→/Enter dalje"),
        (1, "2/3 · PLOČA", "○ ● ○", "→/Enter dalje"),
        (2, "3/3 · NAJAVA I POMOĆ", "○ ○ ●", "→/Enter igraj!"),
    ],
)
def test_stranica_ima_naslov_i_navigaciju(i: int, naslov: str, tocke: str, akcija: str) -> None:
    tekst = stranica(i).plain
    assert tekst.startswith(naslov)
    assert f"{tocke}   ← natrag · {akcija} · Esc preskoči" in tekst


# --- pomoć, izlaz ---


async def test_upitnik_otvara_pomoc_a_escape_zatvara() -> None:
    app = YambApp(42, False)
    async with app.run_test(size=VELICINA) as pilot:
        await pilot.press("question_mark")
        assert isinstance(app.screen, PomocScreen)
        await pilot.press("escape")
        assert not isinstance(app.screen, PomocScreen)
        await pilot.press("question_mark")
        assert isinstance(app.screen, PomocScreen)
        await pilot.press("question_mark")
        assert not isinstance(app.screen, PomocScreen)


async def test_q_prekida_partiju_s_ishodom() -> None:
    app = YambApp(42, False)
    async with app.run_test(size=VELICINA) as pilot:
        await pilot.press("enter")  # nešto upiši da ukupno nije nula
        ukupno = app.igra.ukupno()
        await pilot.press("q")
        assert isinstance(app.screen, KrajScreen)
        await pilot.press("q")
    assert app.return_value == Ishod(app.igra.seed, ukupno, "prekid")
    assert app.return_value.seed == app.igra.seed


async def test_ctrl_c_izlazi_odmah() -> None:
    app = YambApp(42, False)
    async with app.run_test(size=VELICINA) as pilot:
        await pilot.press("ctrl+c")
    assert app.return_value == Ishod(app.igra.seed, 0, "ctrl+c")


# --- kraj partije ---


def odigraj_u_modelu(app: YambApp, akcije: list[int]) -> None:
    """Odigra akcije izravno na modelu: partija tipkama traje oko 95 s, ovako ispod sekunde."""
    rezultat = None
    for akcija in akcije:
        rezultat = app.igra._korak(akcija)
    app.obradi(rezultat)


@pytest.mark.parametrize(
    "tipke_imena",
    [["l", "u", "k", "a"], ["q"], ["question_mark"]],
    ids=["luka", "q", "upitnik"],
)
async def test_enter_u_polju_za_ime_ne_izvrsava_ime_kao_naredbu(tipke_imena: list[str]) -> None:
    """Ime "q" ili "?" ne smije prekinuti partiju ni otvoriti pomoć iznad ekrana kraja."""
    seed = 5
    akcije, ukupno_env = igra_u_envu(seed, True)

    app = YambApp(seed, False)
    async with app.run_test(size=VELICINA) as pilot:
        odigraj_u_modelu(app, akcije)
        await pilot.pause()
        assert isinstance(app.screen, KrajScreen)

        await pilot.press(*tipke_imena, "enter")

        assert isinstance(app.screen, KrajScreen)
        assert not app.screen.upis_imena
        assert not app.screen.query_one("#upis_natpis").display
        kraj_ekrana = [e for e in app.screen_stack if isinstance(e, KrajScreen)]
        assert len(kraj_ekrana) == 1
        assert not any(isinstance(e, PomocScreen) for e in app.screen_stack)

        await pilot.press("q")

    assert app.return_value == Ishod(seed, ukupno_env, "kraj")


async def kraj_bez_upisa(app: YambApp, pilot: Any) -> int:
    """Partija modelom do ekrana kraja, pa Esc (anonimno ime); vraća ukupni rezultat."""
    akcije, ukupno_env = igra_u_envu(5, True)
    odigraj_u_modelu(app, akcije)
    await pilot.pause()
    assert isinstance(app.screen, KrajScreen)
    await pilot.press("escape")
    assert not app.screen.upis_imena
    return ukupno_env


async def test_escape_na_ekranu_kraja_sprema_anonimno_ime() -> None:
    app = YambApp(5, False)
    async with app.run_test(size=VELICINA) as pilot:
        ukupno = await kraj_bez_upisa(app, pilot)

    rekordi, poruka = ucitaj_rekorde()
    assert poruka is None
    assert len(rekordi) == 1
    assert rekordi[0].ime == ANONIMNO
    assert rekordi[0].bodovi == ukupno


async def test_enter_na_ekranu_kraja_pokrece_novu_partiju() -> None:
    app = YambApp(5, False)
    async with app.run_test(size=VELICINA) as pilot:
        await kraj_bez_upisa(app, pilot)
        stara = app.igra

        await pilot.press("enter")

        assert not isinstance(app.screen, KrajScreen)
        assert app.igra is not stara
        assert not app.igra.gotovo
        assert app.igra.ukupno() == 0


async def test_r_na_ekranu_kraja_pokrece_istu_partiju() -> None:
    app = YambApp(5, False)
    async with app.run_test(size=VELICINA) as pilot:
        await kraj_bez_upisa(app, pilot)
        stara = app.igra
        # prvo bacanje iste partije u čistom YambEnv (kockice složene kao u aplikaciji)
        obs, _ = YambEnv().reset(seed=5)
        prva_bacanja = obs["dice"].tolist()

        await pilot.press("r")

        assert not isinstance(app.screen, KrajScreen)
        assert app.igra is not stara
        assert app.igra.seed == 5
        assert app.igra.ukupno() == 0
        assert app.igra.kockice() == prva_bacanja


async def test_tipke_igre_ne_djeluju_na_ekranu_kraja() -> None:
    app = YambApp(5, False)
    async with app.run_test(size=VELICINA) as pilot:
        await kraj_bez_upisa(app, pilot)
        kursor = app.igra.kursor
        ukupno = app.igra.ukupno()
        zadnje = app.igra.zadnje

        await pilot.press("right", "down", "1", "space", "n", "colon")

        assert isinstance(app.screen, KrajScreen)
        assert app.igra.kursor == kursor
        assert app.igra.ukupno() == ukupno
        assert app.igra.zadnje == zadnje
        assert app.igra.zadrzane == [False] * 5
        assert not app.screen.has_class("-naredba")


def rekordi_od(*bodovi: int) -> list[Rekord]:
    rekordi = []
    for b in bodovi:
        rekordi.append(Rekord(ime="LUKA", bodovi=b, seed=1, datum="2026-10-26"))
    return rekordi


@pytest.mark.parametrize(
    ("rekordi", "ukupno", "prekinuto", "natpis"),
    [
        ([], 500, False, "Još nema rekorda, ovo je prvi!"),
        (rekordi_od(300, 200), 500, False, "NEW HIGH SCORE"),
        (rekordi_od(900, 800, 100), 500, False, "TOP 10 · 3. MJESTO"),
        (rekordi_od(*range(900, 890, -1)), 100, False, "Rekord je 900. Probaj opet!"),
        (rekordi_od(900), 500, True, "Prekinuta partija ne ulazi u rekorde."),
    ],
    ids=["prvi", "najbolji", "top10", "ispod_top10", "prekinuta"],
)
async def test_natpis_rekorda_na_ekranu_kraja(
    rekordi: list[Rekord], ukupno: int, prekinuto: bool, natpis: str
) -> None:
    app = YambApp(5, False)
    async with app.run_test(size=VELICINA) as pilot:
        app.push_screen(KrajScreen(ukupno, 5, prekinuto, rekordi, ""))
        await pilot.pause()

        sadrzaj = str(app.screen.query_one("#natpis", Static).content)
        assert natpis in sadrzaj


# --- --unsorted ---


def test_unsorted_kockice_nisu_slozene_a_zadano_jesu() -> None:
    """Bez --unsorted kockice su uzlazno; s njim je barem jedno prvo bacanje neslozeno."""
    neslozeno = False
    for seed in range(20):
        slozene = Igra(seed, False).kockice()
        assert slozene == sorted(slozene)

        pale = Igra(seed, True).kockice()
        if pale != sorted(pale):
            neslozeno = True
    assert neslozeno


# --- cijela partija samo tipkama ---


@pytest.mark.sporo
async def test_cijela_partija_tipkama() -> None:
    """Svaki potez nasumične partije iz YambEnv preveden u tipke; kraj je Ishod "kraj"."""
    seed = 5
    akcije, ukupno_env = igra_u_envu(seed, True)

    # kursor mijenjaju samo strelice, pa se tipke cijele partije mogu složiti unaprijed
    tipke = []
    kursor = (2, 0)
    for akcija in akcije:
        tipke += tipke_za_akciju(akcija, kursor)
        d = decode(akcija)
        if d.kind == "write":
            assert d.col is not None and d.row is not None
            kursor = (d.col, d.row)
        elif d.kind == "announce":
            assert d.row is not None
            kursor = (kursor[0], d.row)

    app = YambApp(seed, False)
    async with app.run_test(size=VELICINA) as pilot:
        await pilot.press(*tipke)
        assert app.igra.gotovo
        assert isinstance(app.screen, KrajScreen)
        await pilot.press("escape")  # rezultat je prvi rekord: Esc sprema anonimno ime
        await pilot.press("q")

    ishod: Any = app.return_value
    assert ishod == Ishod(seed, ukupno_env, "kraj")


# --- animacije i YAMB! efekt (CLI-01-FE5) ---
# Upis yamba teško je dobiti igranjem (pet istih u jednom bacanju), pa se `Igra.primarna` zamijeni
# gotovim `Upis`-om: testira se što aplikacija radi s tim upisom, a ne model.

YAMB_POCETAK_MS = 0.5  # YAMB! se otvara 350 ms nakon upisa


def yamb_upis(bodovi: int = 90, kraj: bool = False) -> Upis:
    return Upis(stupac=2, redak=13, bodovi=bodovi, bonus=False, kraj=kraj)


async def upisi(app: YambApp, pilot: Any, monkeypatch: pytest.MonkeyPatch, upis: Upis) -> None:
    """Enter upiše `upis` (model ga vrati umjesto pravog upisa), pa čeka da prođe odgoda 0,35 s."""
    monkeypatch.setattr(app.igra, "primarna", lambda: upis)
    await pilot.press("enter")
    await pilot.pause(YAMB_POCETAK_MS)


async def test_yamb_otvara_efekt_a_tipka_ga_zatvara(monkeypatch: pytest.MonkeyPatch) -> None:
    app = YambApp(42, False)
    async with app.run_test(size=VELICINA) as pilot:
        await upisi(app, pilot, monkeypatch, yamb_upis())
        assert isinstance(app.screen, YambEfektScreen)

        await pilot.press("x")
        assert not isinstance(app.screen, YambEfektScreen)


async def test_yamb_s_nula_bodova_ne_otvara_efekt(monkeypatch: pytest.MonkeyPatch) -> None:
    """Prekrižen redak yamb (0 bodova) nije yamb: nagrada se ne smije pojaviti."""
    app = YambApp(42, False)
    async with app.run_test(size=VELICINA) as pilot:
        await upisi(app, pilot, monkeypatch, yamb_upis(bodovi=0))
        assert not isinstance(app.screen, YambEfektScreen)


async def test_ekran_kraja_dolazi_tek_nakon_yamb_efekta(monkeypatch: pytest.MonkeyPatch) -> None:
    """Ako je yamb bio 56. upis, igrač najprije vidi efekt, a tek onda rezultate."""
    app = YambApp(42, False)
    async with app.run_test(size=VELICINA) as pilot:
        await upisi(app, pilot, monkeypatch, yamb_upis(kraj=True))
        assert isinstance(app.screen, YambEfektScreen)

        await pilot.press("x")
        await pilot.pause()
        assert isinstance(app.screen, KrajScreen)


async def test_poruke_najave_i_bonusa() -> None:
    """Najava u stupcu najava javlja uspjeh ili neuspjeh, a bonus zasebnu poruku."""
    tris = RETCI.index("tris")
    app = YambApp(42, False)
    async with app.run_test(size=VELICINA):
        poruka = app.query_one("#poruka", Static)

        app.poruka_upisa(Upis(stupac=3, redak=tris, bodovi=29, bonus=False, kraj=False))
        assert str(poruka.render()) == "Najava uspjela: tris +29"

        app.poruka_upisa(Upis(stupac=3, redak=tris, bodovi=0, bonus=False, kraj=False))
        assert str(poruka.render()) == "✗ Najava nije uspjela: tris 0"

        app.poruka_upisa(Upis(stupac=0, redak=tris, bodovi=20, bonus=True, kraj=False))
        assert str(poruka.render()) == "BONUS +30 u stupcu dolje!"


async def test_brojac_ukupno_stize_tocno_do_novog_zbroja(monkeypatch: pytest.MonkeyPatch) -> None:
    """Uz uključene animacije UKUPNO broji do pravog zbroja (12 koraka po 40 ms)."""
    monkeypatch.setenv("TEXTUAL_ANIMATIONS", "full")
    app = YambApp(42, False)
    async with app.run_test(size=VELICINA) as pilot:
        await pilot.press("enter")
        assert app.igra.ukupno() > 0  # inače brojač ne bi imao što brojati

        await pilot.pause(0.8)
        assert app.prikazano_ukupno == app.igra.ukupno()


async def test_brojac_bez_animacija_odmah_pokazuje_zbroj() -> None:
    app = YambApp(42, False)
    async with app.run_test(size=VELICINA) as pilot:
        await pilot.press("enter")
        assert app.prikazano_ukupno == app.igra.ukupno()


# --- male animacije ploče: vremena iz §Animacije, bez pokretanja aplikacije ---


def ploca_s_efektom(vrsta: str) -> tuple[Ploca, float]:
    """Ploča s pokrenutim efektom na polju (2, 0); vraća ploču i početak efekta."""
    ploca = Ploca(Igra(42, False))
    ploca.pokreni((2, 0), vrsta)
    return ploca, ploca.efekti[(2, 0)][1]


def test_bljesak_ima_dva_bijela_bljeska_po_250_ms(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("TEXTUAL_ANIMATIONS", "full")
    ploca, t0 = ploca_s_efektom("bljesak")

    bijelo = []
    for ms in (0, 300, 600, 800):
        bijelo.append(ploca.stanje_efekta((2, 0), t0 + ms / 1000)[0])
    assert bijelo == [True, False, True, False]

    assert ploca.stanje_efekta((2, 0), t0 + 1.05) == (False, 0)
    assert (2, 0) not in ploca.efekti  # nakon kraja efekt se briše


def test_tresenje_pomice_sadrzaj_lijevo_desno_pa_natrag(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("TEXTUAL_ANIMATIONS", "full")
    ploca, t0 = ploca_s_efektom("tresi")

    pomaci = []
    for ms in (10, 100, 190, 300):
        pomaci.append(ploca.stanje_efekta((2, 0), t0 + ms / 1000)[1])
    assert pomaci == [-1, 1, 0, 0]


def test_animacije_none_ne_pokrecu_efekte_ploce(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("TEXTUAL_ANIMATIONS", "none")
    ploca = Ploca(Igra(42, False))
    ploca.pokreni((2, 0), "bljesak")
    ploca.pokreni((2, 0), "tresi")
    assert ploca.efekti == {}
