"""Testovi YAMB! efekata (CLI-01-FE5): čiste funkcije sličica, bez Textuala i bez terminala.

Svaki dizajn računa sličicu kao mrežu znakova s bojama za trenutak `t`. Provjerava se ono što
bi igrača stvarno pokvarilo: sličica izvan 60 × 15 ili s krivom bojom, natpis koji na kraju nije
potpun, drugačiji rezultat za isti seed i ekran koji mrežu krivo pretvori u tekst.
"""

import random
import re
from collections import Counter

import pytest

from yamb_env.cli.tui import efekti
from yamb_env.cli.tui.efekti import DIZAJNI, PALETA, Mreza
from yamb_env.cli.tui.yamb_efekt import u_tekst

VREMENA = (0, 500, 1600, 4000, 100_000)
ZAVRSNO = 100_000
BOJA = re.compile(r"#[0-9a-f]{6}")


def sve_slicice(dizajn: efekti.Dizajn, seed: int, broj: int = 4) -> list[Mreza]:
    """Sličice dizajna u svim VREMENA, uz svjež `random.Random(seed)`."""
    stanje = dizajn.pripremi(broj, random.Random(seed))
    return [dizajn.slicica(t, stanje) for t in VREMENA]


def znakovi_u_mrezi(mreza: Mreza) -> Counter[str]:
    brojac: Counter[str] = Counter()
    for redak in mreza:
        for celija in redak:
            if celija is not None:
                brojac[celija[0]] += 1
    return brojac


@pytest.mark.parametrize("dizajn", DIZAJNI, ids=lambda d: d.ime)
def test_slicice_imaju_ispravne_dimenzije_i_boje(dizajn: efekti.Dizajn) -> None:
    """Mreža je točno `visina × sirina`, ne veća od 60 × 15, a svaka boja je `#rrggbb`."""
    assert dizajn.sirina <= 60
    assert dizajn.visina <= 15

    for t, mreza in zip(VREMENA, sve_slicice(dizajn, 1), strict=True):
        assert len(mreza) == dizajn.visina, f"t={t}"
        for redak in mreza:
            assert len(redak) == dizajn.sirina, f"t={t}"
            for celija in redak:
                if celija is not None:
                    znak, boja = celija
                    assert len(znak) == 1
                    assert BOJA.fullmatch(boja), f"t={t}: boja {boja!r}"


@pytest.mark.parametrize("dizajn", DIZAJNI, ids=lambda d: d.ime)
def test_isti_seed_daje_iste_slicice(dizajn: efekti.Dizajn) -> None:
    """Sva nasumičnost ide kroz predani `rng`, pa isti seed ponavlja isti efekt."""
    assert sve_slicice(dizajn, 7) == sve_slicice(dizajn, 7)


def test_blok_na_kraju_ima_cijeli_natpis_na_svojim_mjestima() -> None:
    """Za sva tri efekta (kiša, dešifriranje, snop) na kraju je svaki znak crteža na svom mjestu."""
    blok = DIZAJNI[0]
    vidjeni_efekti = set()

    # različiti seedovi biraju različite efekte; do 30 seedova sigurno ih pokrije sva tri
    for seed in range(30):
        stanje = blok.pripremi(4, random.Random(seed))
        vidjeni_efekti.add(stanje["efekt"])
        mreza = blok.slicica(ZAVRSNO, stanje)

        for y, redak in enumerate(efekti.BLOK):
            for x, znak in enumerate(redak):
                if znak == " ":
                    assert mreza[y][x] is None, f"seed {seed}: višak na ({x}, {y})"
                else:
                    celija = mreza[y][x]
                    assert celija is not None, f"seed {seed}: fali ({x}, {y})"
                    assert celija[0] == znak, f"seed {seed}: kriv znak na ({x}, {y})"

    assert len(vidjeni_efekti) == 3


def test_neon_sjena_na_kraju_ima_sve_znakove_crteza() -> None:
    """Nijedan znak natpisa ne smije ispasti iz mreže (npr. zbog pomaka izvan visine)."""
    neon = DIZAJNI[1]
    mreza = neon.slicica(ZAVRSNO, neon.pripremi(4, random.Random(1)))

    ocekivano: Counter[str] = Counter()
    for redak in efekti.SJENA:
        for znak in redak:
            if znak != " ":
                ocekivano[znak] += 1

    assert znakovi_u_mrezi(mreza) == ocekivano


def test_tetris_na_kraju_ima_sve_kvadratice_slova() -> None:
    """Svaki piksel slova YAMB! je dvostruki blok (2 znaka široko) i na kraju su svi sjeli."""
    tetris = DIZAJNI[2]
    mreza = tetris.slicica(ZAVRSNO, tetris.pripremi(4, random.Random(1)))

    pikseli = 0
    for slovo in "YAMB!":
        for redak in efekti.PIKSELI[slovo]:
            pikseli += redak.count("X")

    assert znakovi_u_mrezi(mreza)["█"] == 2 * pikseli


@pytest.mark.parametrize("broj", [1, 6])
def test_kockice_na_kraju_pokazuju_zadani_broj_na_svih_pet(broj: int) -> None:
    """Broj iz upisanog yamba stiže do crteža: pet kockica, svaka s `broj` točkica."""
    kockice = DIZAJNI[3]
    mreza = kockice.slicica(4000, kockice.pripremi(broj, random.Random(1)))

    assert znakovi_u_mrezi(mreza)["●"] == 5 * broj


def test_paleta_je_ciklicka_i_prolazi_kroz_zadane_boje() -> None:
    """Na početku je prva boja, u 1/7 druga (7 odsječaka), a u = 1 se vraća na početak."""
    assert efekti.paleta(0) == PALETA[0]
    assert efekti.paleta(1 / 7) == PALETA[1]
    assert efekti.paleta(1) == efekti.paleta(0)
    assert BOJA.fullmatch(efekti.paleta(0.4321))


def test_u_tekst_slaze_mrezu_u_retke_iste_sirine() -> None:
    """Svaki redak mreže je jedan redak teksta, prazna ćelija je razmak."""
    mreza: Mreza = [
        [("A", "#ffffff"), None, ("B", "#ff0000")],
        [None, ("C", "#00ff00"), None],
    ]

    assert u_tekst(mreza).plain == "A B\n C "


def test_animacije_se_iskljucuju_s_textual_animations_none(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("TEXTUAL_ANIMATIONS", raising=False)
    assert efekti.animacije_ukljucene()

    monkeypatch.setenv("TEXTUAL_ANIMATIONS", "none")
    assert not efekti.animacije_ukljucene()
