"""Testovi modela sučelja v2 (CLI-01-FE2): model, raspored, boje i `velika_kockica`.

Sve radi bez Textuala i bez terminala: model drži pravi `YambEnv`, pa se stanja dobivaju
igranjem, a dopuštenost se uvijek čita iz maske. Poruke se provjeravaju slovo po slovo.
"""

from typing import Any

import numpy as np
import pytest

from yamb_env import scoring
from yamb_env.actions import STUPCI, announce, decode, write
from yamb_env.cli.play import explain_illegal
from yamb_env.cli.render import ROW_LABELS
from yamb_env.cli.tui import boje, raspored
from yamb_env.cli.tui.kockice import velika_kockica
from yamb_env.cli.tui.model import Igra, Upis, izracun
from yamb_env.env import YambEnv

POTEZ_SVE_ZADRZANE = "Sve kockice su zadržane. Pusti barem jednu (1–5) pa baci."
POTEZ_SAMO_NAJAVA = "Ostao je samo stupac najava: najprije najavi polje (N)."


def odigraj(igra: Igra, akcija: int) -> Upis | str | None:
    """Odigra akciju isključivo preko javnih metoda modela (ono što rade tipke)."""
    d = decode(akcija)
    if d.kind == "reroll":
        assert d.mask is not None
        # bit i maske je 1 ako se kockica i baca; zadržane su one s bitom 0
        igra.zadrzane = [(d.mask & (1 << i)) == 0 for i in range(5)]
        return igra.baci()
    assert d.row is not None
    if d.kind == "announce":
        igra.kursor = (0, d.row)
        return igra.najavi()
    assert d.col is not None
    igra.kursor = (d.col, d.row)
    return igra.primarna()


def do_prisilne_najave(igra: Igra) -> None:
    """Upisuje u dolje, gore i slobodnu (prvo dopušteno polje) dok ne ostane samo najava."""
    for _ in range(42):  # 3 stupca × 14 redaka
        for stupac in range(3):
            for redak in range(14):
                if igra.dopusten_upis(stupac, redak):
                    igra.kursor = (stupac, redak)
                    igra.primarna()
                    break
            else:
                continue
            break


def prva_dopustena(igra: Igra) -> int:
    """Prva dopuštena akcija u trenutnom stanju (isti izbor kao `np.flatnonzero(...)[0]`)."""
    return int(np.flatnonzero(igra.info["action_mask"])[0])


# --- raspored ---


def test_redci_ploce_polja_redom_i_visina() -> None:
    """14 redaka "polje" ide redom 0–13, ukupna visina je 40, a lista ima 26 redaka."""
    redci = raspored.redci_ploce()
    polja = [indeks for vrsta, indeks in redci if vrsta == "polje"]
    assert polja == list(range(14))
    assert len(redci) == 26

    visina = 0
    for vrsta, _ in redci:
        if vrsta == "polje":
            visina += raspored.VISINA_POLJA
        else:
            visina += 1
    assert visina == 40


# --- boje ---


def test_pomijesaj_rubovi_i_sredina() -> None:
    """t = 0 daje prvu boju, t = 1 drugu, t = 0.5 aritmetičku sredinu."""
    assert boje.pomijesaj("#000000", "#ffffff", 0) == "#000000"
    assert boje.pomijesaj("#000000", "#ffffff", 1) == "#ffffff"
    assert boje.pomijesaj("#000000", "#ffffff", 0.5) == "#808080"
    assert boje.pomijesaj("#102030", "#305070", 0.5) == "#203850"


def svjetlina(boja: str) -> int:
    """Zbroj r + g + b heks boje `#rrggbb`."""
    return int(boja[1:3], 16) + int(boja[3:5], 16) + int(boja[5:7], 16)


@pytest.mark.parametrize(
    ("t", "najsvjetliji"),
    [
        (0.0, 0),  # odsjaj je na lijevom rubu
        (1.2, 9),  # nakon jednog prolaza na desnom rubu (zadnji znak, sirina 10)
        (2.4, 0),  # nakon povratka opet na lijevom rubu
    ],
)
def test_boja_sirene_najsvjetlija_na_rubu(t: float, najsvjetliji: int) -> None:
    """Odsjaj ide lijevo → desno → lijevo; u zadanom t najsvjetliji je očekivani znak."""
    sirina = 10
    osnovna = boje.DOLJE
    boje_znakova = [boje.boja_sirene(osnovna, k, sirina, t) for k in range(sirina)]
    najjaca = max(svjetlina(b) for b in boje_znakova)
    assert svjetlina(boje_znakova[najsvjetliji]) == najjaca
    # daleko od odsjaja boja je osnovna
    assert boje_znakova[sirina - 1 - najsvjetliji] == osnovna


# --- pomak kursora, zadržavanje, bacanje ---


def test_pomakni_ne_prelazi_rub() -> None:
    """Kursor se zaustavlja na rubovima ploče (stupci 0–3, reci 0–13)."""
    igra = Igra(42, False)
    assert igra.kursor == (2, 0)
    igra.pomakni(0, -1)
    assert igra.kursor == (2, 0)
    igra.pomakni(1, 0)
    igra.pomakni(1, 0)
    assert igra.kursor == (3, 0)
    for _ in range(20):
        igra.pomakni(0, 1)
    assert igra.kursor == (3, 13)
    for _ in range(5):
        igra.pomakni(-1, 0)
    assert igra.kursor == (0, 13)
    igra.pomakni(2, -3)
    assert igra.kursor == (2, 10)


def test_zadrzi_mijenja_samo_zadanu_poziciju() -> None:
    """Zadržavanje preklapa samo kockicu i; ponovni poziv je pušta."""
    igra = Igra(42, False)
    assert igra.zadrzi(1) is None
    assert igra.zadrzane == [False, True, False, False, False]
    assert igra.zadrzi(4) is None
    assert igra.zadrzane == [False, True, False, False, True]
    assert igra.zadrzi(1) is None
    assert igra.zadrzane == [False, False, False, False, True]


def test_baci_sve_zadrzano_vraca_poruku_i_ne_mijenja_stanje() -> None:
    """Bacanje sa svih pet zadržanih je poruka; opažanje i brojač bacanja ostaju isti."""
    igra = Igra(42, False)
    for i in range(5):
        igra.zadrzi(i)
    prije = {k: np.copy(v) for k, v in igra.obs.items()}
    assert igra.baci() == POTEZ_SVE_ZADRZANE
    for kljuc, vrijednost in prije.items():
        assert np.array_equal(igra.obs[kljuc], vrijednost)
    assert igra.zadnje == ""


def test_baci_baca_nezadrzane_i_cisti_zadrzane() -> None:
    """Uspješno bacanje troši bacanje, briše zadržane i zapisuje rečenicu Zadnje."""
    igra = Igra(42, True)
    prije = igra.kockice()
    igra.zadrzi(0)
    igra.zadrzi(1)
    igra.zadrzi(2)
    assert igra.baci() is None
    assert int(igra.obs["roll"]) == 2
    assert igra.zadrzane == [False] * 5
    assert igra.kockice()[:3] == prije[:3]
    nove = " ".join(str(x) for x in igra.kockice())
    zadrzano = ",".join(str(x) for x in prije[:3])
    assert igra.zadnje == f"zadržao {zadrzano} · bacio 2 kockice → {nove}"


def test_zadnje_bacio_sve_i_jednu_kockicu() -> None:
    """Rečenica Zadnje za bacanje svih i jedne kockice (oblici riječi)."""
    igra = Igra(42, True)
    assert igra.baci() is None
    nove = " ".join(str(x) for x in igra.kockice())
    assert igra.zadnje == f"bacio sve kockice → {nove}"

    prije = igra.kockice()
    for i in range(4):
        igra.zadrzi(i)
    assert igra.baci() is None
    zadrzano = ",".join(str(x) for x in prije[:4])
    nove = " ".join(str(x) for x in igra.kockice())
    assert igra.zadnje == f"zadržao {zadrzano} · bacio 1 kockicu → {nove}"


def test_nema_bacanja_nakon_trece_kockice() -> None:
    """Nakon 3. bacanja zadrži i baci vraćaju poruku, a polja se i dalje upisuju."""
    igra = Igra(42, False)
    igra.baci()
    igra.baci()
    assert int(igra.obs["roll"]) == 3
    poruka = "Nema više bacanja (već 3/3), upiši rezultat."
    assert igra.baci() == poruka
    assert igra.zadrzi(0) == poruka


# --- primarna, najava ---


def test_primarna_nedopusten_upis_vraca_objasnjenje() -> None:
    """Enter na (dolje, 6) u praznom stupcu: poruka iz explain_illegal, stanje nepromijenjeno."""
    igra = Igra(42, False)
    igra.kursor = (0, 5)
    ocekivano = explain_illegal(write(0, 5), igra.obs)
    assert isinstance(ocekivano, str)
    assert igra.primarna() == ocekivano
    assert int(igra.obs["turn"]) == 0
    assert igra.zadnje == ""


def test_primarna_upisuje_u_slobodnu() -> None:
    """Enter na slobodna·1 upisuje bodove prema scoring.score i vraća Upis."""
    igra = Igra(42, False)
    kockice = igra.kockice()
    igra.kursor = (2, 0)
    rezultat = igra.primarna()
    bodovi = scoring.score(0, kockice)
    assert rezultat == Upis(2, 0, bodovi, False, False)
    assert int(igra.obs["board"][2, 0]) == bodovi
    assert igra.zadnji_upis == (2, 0)
    assert igra.zadnje == f"upisao {ROW_LABELS[0]} u {STUPCI[2]}: {bodovi}"
    assert int(igra.obs["turn"]) == 1
    assert int(igra.obs["roll"]) == 1  # novi potez, nove kockice


def test_enter_na_najavi_najavljuje_pa_upisuje() -> None:
    """Prvi Enter na najava·tris (nakon 1. bacanja) najavljuje, drugi upisuje."""
    igra = Igra(42, False)
    igra.kursor = (3, 9)
    assert igra.primarna() is None
    assert int(igra.obs["announced"]) == 9
    assert igra.zadnje == f"najavio {ROW_LABELS[9]}"

    kockice = igra.kockice()
    rezultat = igra.primarna()
    assert isinstance(rezultat, Upis)
    assert (rezultat.stupac, rezultat.redak) == (3, 9)
    assert rezultat.bodovi == scoring.score(9, kockice)
    assert int(igra.obs["announced"]) == -1


def test_enter_na_najavi_nakon_drugog_bacanja_vraca_poruku() -> None:
    """Nakon 2. bacanja najava više nije moguća; Enter vraća objašnjenje."""
    igra = Igra(42, False)
    assert igra.baci() is None
    igra.kursor = (3, 9)
    ocekivano = explain_illegal(write(3, 9), igra.obs)
    rezultat = igra.primarna()
    assert rezultat == ocekivano
    assert isinstance(rezultat, str)
    assert int(igra.obs["announced"]) == -1


def test_najavi_najavljuje_redak_kursora_u_stupcu_slobodna() -> None:
    """Tipka N najavljuje redak pod kursorom i kad kursor nije u stupcu najava."""
    igra = Igra(42, False)
    igra.kursor = (2, 9)
    assert igra.najavi() is None
    assert int(igra.obs["announced"]) == 9


def test_najavi_nakon_drugog_bacanja_vraca_poruku() -> None:
    igra = Igra(42, False)
    igra.baci()
    igra.kursor = (2, 9)
    assert igra.najavi() == explain_illegal(announce(9), igra.obs)
    assert igra.najavi() == "Najava je moguća samo odmah nakon 1. bacanja."


def test_prisilna_najava_zadrzi_i_baci_vracaju_poruku() -> None:
    """Kad su dolje, gore i slobodna puni, ostaje samo najava: zadrži i baci to kažu."""
    igra = Igra(0, False)
    do_prisilne_najave(igra)
    assert int(igra.obs["turn"]) == 42
    assert int(igra.obs["announced"]) == -1
    assert igra.zadrzi(2) == POTEZ_SAMO_NAJAVA
    assert igra.baci() == POTEZ_SAMO_NAJAVA
    assert igra.zadrzane == [False] * 5

    opis = igra.opis_polja()
    assert "Enter/N najavi" in opis.tipke
    assert "1–5 zadrži" not in opis.tipke


def test_najava_pa_upis_u_prisilnoj_najavi_do_kraja_partije() -> None:
    """Zadnjih 14 poteza je najava pa upis u stupac najava; partija završava 56. upisom."""
    igra = Igra(0, False)
    do_prisilne_najave(igra)
    zadnji: Upis | str | None = None
    for redak in range(14):
        assert odigraj(igra, announce(redak)) is None
        assert int(igra.obs["announced"]) == redak
        zadnji = odigraj(igra, write(3, redak))
    assert isinstance(zadnji, Upis)
    assert zadnji.kraj
    assert igra.gotovo


# --- Upis.bonus ---


def test_upis_bonus_tocno_kad_stupac_prvi_put_dobije_bonus() -> None:
    """Igra gotovo samo dolje s ciljanim zadržavanjem; bonus je True točno jednom."""
    igra = Igra(12, True)
    bonusa = 0
    for _ in range(14):
        stupac = igra.obs["board"][0]
        sljedeci = next(r for r in range(14) if stupac[r] == -1)
        if sljedeci < 6:
            broj = sljedeci + 1
            # zadržavaj kockice željenog broja dok ima još bacanja
            while int(igra.obs["roll"]) < 3 and any(k != broj for k in igra.kockice()):
                igra.zadrzane = [k == broj for k in igra.kockice()]
                assert igra.baci() is None

        prije = scoring.column_totals(igra.obs["board"])[0, 1]
        igra.kursor = (0, sljedeci)
        rezultat = igra.primarna()
        assert isinstance(rezultat, Upis)
        poslije = scoring.column_totals(igra.obs["board"])[0, 1]

        assert rezultat.bonus == (prije == 0 and poslije == 30)
        if rezultat.bonus:
            bonusa += 1
    assert bonusa == 1


def test_upis_bonus_je_false_bez_bonusa() -> None:
    """Upis bez bonusa ima bonus False (i `kraj` False prije 56. upisa)."""
    igra = Igra(42, False)
    igra.kursor = (2, 0)
    rezultat = igra.primarna()
    assert isinstance(rezultat, Upis)
    assert rezultat.bonus is False
    assert rezultat.kraj is False


# --- opis_polja ---


def test_opis_polja_dopusteno() -> None:
    igra = Igra(42, False)
    igra.kursor = (2, 0)
    opis = igra.opis_polja()
    bodovi = scoring.score(0, igra.kockice())
    assert opis.naslov == "1 · slobodna"
    assert opis.stanje == "dopušteno"
    assert opis.bodovi == bodovi
    assert opis.pravilo == "Zbroj kockica s brojem 1."
    assert opis.izracun == izracun(0, igra.kockice())
    assert opis.razlog is None
    assert opis.napomena == "Slobodna se puni bilo kojim redom."
    assert f"Enter upiši {bodovi}" in opis.tipke
    assert "1–5 zadrži" in opis.tipke and "Space baci" in opis.tipke
    assert opis.tipke.endswith("? pomoć")


def test_opis_polja_najava() -> None:
    igra = Igra(42, False)
    igra.kursor = (3, 9)
    opis = igra.opis_polja()
    assert opis.stanje == "najava"
    assert opis.bodovi is None
    assert opis.razlog is None
    assert opis.napomena.startswith("Nakon najave do kraja poteza smiješ upisati samo ovo polje.")
    assert f"Ako ne dobiješ {ROW_LABELS[9]}, upisuje se 0." in opis.napomena
    assert f"Enter/N najavi {ROW_LABELS[9]}" in opis.tipke


def test_opis_polja_popunjeno() -> None:
    igra = Igra(42, False)
    igra.kursor = (2, 0)
    rezultat = igra.primarna()
    assert isinstance(rezultat, Upis)
    opis = igra.opis_polja()
    assert opis.stanje == "popunjeno"
    assert opis.bodovi == rezultat.bodovi
    assert opis.izracun is None
    assert opis.razlog is None


def test_opis_polja_nije_dopusteno() -> None:
    igra = Igra(42, False)
    igra.kursor = (0, 5)
    opis = igra.opis_polja()
    assert opis.stanje == "nije dopušteno"
    assert opis.bodovi is None
    assert opis.razlog == explain_illegal(write(0, 5), igra.obs)
    assert opis.napomena == "Dolje se puni redom, od 1 prema yambu."
    assert opis.izracun is not None


def test_opis_polja_nakon_treceg_bacanja_nema_tipki_za_bacanje() -> None:
    igra = Igra(42, False)
    igra.baci()
    igra.baci()
    opis = igra.opis_polja()
    assert "nema više bacanja: odaberi polje" in opis.tipke
    assert "Space baci" not in opis.tipke


# --- izracun ---


# (redak, kockice s bodovima, očekivani tekst), (redak, kockice bez bodova, očekivani tekst)
IZRACUNI_S_BODOVIMA = [
    (0, [1, 1, 2, 3, 4], "2 × 1 = 2"),
    (1, [2, 2, 2, 3, 4], "3 × 2 = 6"),
    (2, [3, 1, 2, 5, 6], "1 × 3 = 3"),
    (3, [4, 4, 4, 4, 1], "4 × 4 = 16"),
    (4, [5, 5, 5, 5, 5], "5 × 5 = 25"),
    (5, [6, 6, 1, 2, 3], "2 × 6 = 12"),
    (6, [1, 2, 3, 4, 6], "1+2+3+4+6 = 16"),
    (7, [6, 6, 5, 5, 4], "4+5+5+6+6 = 26"),
    (8, [2, 2, 5, 5, 6], "2+2 + 5+5 + 10 = 24"),
    (9, [4, 4, 4, 1, 2], "4+4+4 + 20 = 32"),
    (10, [1, 2, 3, 4, 5], "mala skala 1–5 = 45"),
    (10, [2, 3, 4, 5, 6], "velika skala 2–6 = 50"),
    (11, [3, 3, 3, 5, 5], "3+3+3+5+5 + 40 = 59"),
    (12, [3, 3, 3, 3, 5], "3+3+3+3 + 50 = 62"),
    (13, [6, 6, 6, 6, 6], "6+6+6+6+6 + 60 = 90"),
]

IZRACUNI_NEMA = [
    (0, [2, 2, 3, 4, 5], "nema jedinica → 0"),
    (1, [1, 3, 3, 4, 5], "nema dvica → 0"),
    (2, [1, 2, 4, 5, 6], "nema trica → 0"),
    (3, [1, 2, 3, 5, 6], "nema četvorki → 0"),
    (4, [1, 2, 3, 4, 6], "nema petica → 0"),
    (5, [1, 2, 3, 4, 5], "nema šestica → 0"),
    (8, [1, 2, 3, 4, 6], "nema dva para → 0"),
    (9, [1, 2, 3, 4, 6], "nema tri iste → 0"),
    (10, [1, 2, 3, 4, 6], "nema skale → 0"),
    (11, [1, 1, 2, 3, 4], "nema fulla → 0"),
    (12, [1, 1, 1, 2, 3], "nema četiri iste → 0"),
    (13, [1, 2, 3, 4, 5], "nema pet istih → 0"),
]


@pytest.mark.parametrize(("redak", "kockice", "tekst"), IZRACUNI_S_BODOVIMA)
def test_izracun_s_bodovima(redak: int, kockice: list[int], tekst: str) -> None:
    assert izracun(redak, kockice) == tekst


@pytest.mark.parametrize(("redak", "kockice", "tekst"), IZRACUNI_NEMA)
def test_izracun_nema(redak: int, kockice: list[int], tekst: str) -> None:
    assert scoring.score(redak, kockice) == 0
    assert izracun(redak, kockice) == tekst


def test_izracun_pokriva_svih_14_redaka() -> None:
    """Svaki redak 0–13 ima primjer s bodovima; max i min nemaju "nema" (uvijek vrijede)."""
    assert {r for r, _, _ in IZRACUNI_S_BODOVIMA} == set(range(14))
    assert {r for r, _, _ in IZRACUNI_NEMA} | {6, 7} == set(range(14))


# --- naredba ---


def test_naredba_zadrzi_i_baci_ostale() -> None:
    """`z 1 2 3` zadrži pozicije 1–3 i baci 4 i 5; zadnje to opisuje."""
    igra = Igra(42, True)
    prije = igra.kockice()
    assert igra.naredba("z 1 2 3") is None
    assert igra.kockice()[:3] == prije[:3]
    assert int(igra.obs["roll"]) == 2
    nove = " ".join(str(x) for x in igra.kockice())
    zadrzano = ",".join(str(x) for x in prije[:3])
    assert igra.zadnje == f"zadržao {zadrzano} · bacio 2 kockice → {nove}"


def test_naredba_upis_vraca_upis() -> None:
    igra = Igra(42, False)
    kockice = igra.kockice()
    rezultat = igra.naredba("u s 1")
    assert rezultat == Upis(2, 0, scoring.score(0, kockice), False, False)


def test_naredba_nepoznata_i_nedopustena() -> None:
    igra = Igra(42, False)
    assert igra.naredba("x") == "Nepoznata naredba „x”. Upiši ? za pomoć."
    assert igra.naredba("b 9") == "Pozicije kockica su 1–5."
    assert igra.naredba("u d 6") == explain_illegal(write(0, 5), igra.obs)
    assert int(igra.obs["turn"]) == 0


# --- cijela partija kroz model ---


def partija_u_envu(seed: int, nasumicno: bool) -> tuple[list[int], int]:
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


@pytest.mark.parametrize(("seed", "nasumicno"), [(42, False), (7, False), (42, True), (3, True)])
def test_cijela_partija_kroz_model_jednaka_envu(seed: int, nasumicno: bool) -> None:
    """Isti tijek akcija kroz metode modela daje isti ukupni rezultat kao čisti YambEnv."""
    akcije, ukupno_env = partija_u_envu(seed, nasumicno)

    igra = Igra(seed, False)
    zadnji: Any = None
    for akcija in akcije:
        assert not igra.gotovo
        zadnji = odigraj(igra, akcija)
        assert not isinstance(zadnji, str), zadnji

    assert igra.gotovo
    assert isinstance(zadnji, Upis)
    assert zadnji.kraj
    assert igra.ukupno() == ukupno_env


def test_prva_dopustena_politika_je_ista_u_modelu() -> None:
    """Politika "prva dopuštena akcija" vođena stanjem modela (ne unaprijed snimljena)."""
    _, ukupno_env = partija_u_envu(42, False)
    igra = Igra(42, False)
    while not igra.gotovo:
        rezultat = odigraj(igra, prva_dopustena(igra))
        assert not isinstance(rezultat, str), rezultat
    assert igra.ukupno() == ukupno_env


# --- velika kockica ---


@pytest.mark.parametrize("v", [1, 2, 3, 4, 5, 6])
def test_velika_kockica_oblik_i_broj_tockica(v: int) -> None:
    """5 redaka širine 9; broj znakova "●" jednak vrijednosti kockice."""
    redci = velika_kockica(v)
    assert len(redci) == 5
    for redak in redci:
        assert len(redak) == raspored.SIRINA_KOCKICE
    assert sum(redak.count("●") for redak in redci) == v
    assert redci[0] == "╭───────╮"
    assert redci[-1] == "╰───────╯"
