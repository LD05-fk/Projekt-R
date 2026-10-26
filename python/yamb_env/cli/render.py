"""Rich omotači oko `yamb_env.render`: boje, kockice i popis dopuštenih poteza.

Stilovi su iz `dokumentacija/07-dashboard-i-terminal.md` §Stil (Rich). Boja je uvijek samo
dodatak: svaka informacija postoji i kao tekst, pa ekran radi i s `NO_COLOR`.
"""

from typing import Any

import numpy as np
from numpy.typing import NDArray
from rich.console import Group
from rich.text import Text

from yamb_env import actions, scoring
from yamb_env.render import STUPCI, render_state

COL_LABELS = ["dolje ↓", "gore ↑", "slobodna", "najava"]
ROW_LABELS = [
    "1",
    "2",
    "3",
    "4",
    "5",
    "6",
    "max",
    "min",
    "dva para",
    "tris",
    "skala",
    "full",
    "poker",
    "yamb",
]
OZNAKE_ZBROJEVA = ["zbroj 1–6", "bonus", "srednji", "zbroj donji", "ukupno"]

STIL_OKVIR = "dim"
STIL_NASLOV = "bold"  # nazivi stupaca, `Dopušteno:`, `UKUPNO: N`, vrijednosti retka ukupno
STIL_ZBROJ = "dim"  # oznake zbrojeva
STIL_ZADNJI = "bold"
STIL_SLJEDECI = "on spring_green4"
STIL_NAJAVA_REDAK = "bold yellow"
STIL_NAJAVA_CELIJA = "on yellow4"
STIL_NAPOMENA = "bold yellow"
STIL_PRIMJER = "cyan"
STIL_BODOVI = "bold"
STIL_OZNAKA = "dim"  # `bacanje:`, `upis:`, `najava:`, pozicije kockica

ZNAKOVI_OKVIRA = "─│┌┬┐├┼┤└┴┘"
SIRINA_HINTOVA = 100  # nijedan redak bloka „Dopušteno” ne prelazi 100 znakova
UVLAKA = "  "
SIRINA_OZNAKE = 9  # „bacanje: ”, „upis:    ”, „najava:  ”


def board_view(
    board: NDArray[np.int16],
    dice: NDArray[np.uint8],
    roll: int,
    announced: int,
    *,
    last_written: tuple[int, int] | None = None,
    next_cells: set[tuple[int, int]] | None = None,
) -> Text:
    """Ploča i redak `UKUPNO: N` iz `render_state` uz Rich stil.

    Podebljano je zadnje upisano polje (u tekstu ima `*`), `next_cells` dobiju obojenu
    pozadinu, a najavljeni redak žuti naziv i obojenu ćeliju u stupcu najava.
    """
    tekst = render_state(board, dice, roll, announced, highlight=last_written, status=False)
    t = Text(tekst)
    t.highlight_regex(f"[{ZNAKOVI_OKVIRA}]+", STIL_OKVIR)

    retci = tekst.split("\n")
    pocetak = 0  # položaj prvog znaka retka u cijelom tekstu
    for i, redak in enumerate(retci):
        if i == 1:
            # redak s nazivima stupaca
            for od, do in _celije(redak, pocetak):
                t.stylize(STIL_NASLOV, od, do)
        elif redak.startswith("UKUPNO"):
            t.stylize(STIL_NASLOV, pocetak, pocetak + len(redak))
        elif redak.startswith("│"):
            _stiliziraj_redak(t, redak, pocetak, announced, last_written, next_cells)
        pocetak += len(redak) + 1
    return t


def _stiliziraj_redak(
    t: Text,
    redak: str,
    pocetak: int,
    announced: int,
    last_written: tuple[int, int] | None,
    next_cells: set[tuple[int, int]] | None,
) -> None:
    """Stil jednog retka ploče s oznakom: polja (redci 0–13) ili zbroj."""
    oznaka = redak.split("│")[1].strip()
    od_oznake = pocetak + redak.index(oznaka, 1)
    do_oznake = od_oznake + len(oznaka)
    celije = _celije(redak, pocetak)

    if oznaka in OZNAKE_ZBROJEVA:
        t.stylize(STIL_ZBROJ, od_oznake, do_oznake)
        if oznaka == "ukupno":
            for od, do in celije:
                t.stylize(STIL_NASLOV, od, do)
        return

    if oznaka not in ROW_LABELS:
        return
    r = ROW_LABELS.index(oznaka)
    if r == announced:
        t.stylize(STIL_NAJAVA_REDAK, od_oznake, do_oznake)

    for c, (od, do) in enumerate(celije):
        # pozadina bez rubnih razmaka, da se ćelije ne stope s okvirom
        if next_cells and (c, r) in next_cells:
            t.stylize(STIL_SLJEDECI, od + 1, do - 1)
        if c == 3 and r == announced:
            t.stylize(STIL_NAJAVA_CELIJA, od + 1, do - 1)
        if (c, r) == last_written:
            t.stylize(STIL_ZADNJI, od, do)


def _celije(redak: str, pocetak: int) -> list[tuple[int, int]]:
    """Rasponi (od, do) četiri polja retka u cijelom tekstu, bez okvira `│`."""
    crte = []
    for i, znak in enumerate(redak):
        if znak == "│":
            crte.append(i)

    # crte[0]–crte[1] omeđuju oznaku retka, a svaki sljedeći par jedan stupac
    rasponi = []
    for k in range(1, len(crte) - 1):
        od = pocetak + crte[k] + 1
        do = pocetak + crte[k + 1]
        rasponi.append((od, do))
    return rasponi


def column_summary(board: NDArray[np.int16]) -> Text:
    """Redak `UKUPNO: N` iz `scoring.column_totals(board)`."""
    z = scoring.column_totals(board)
    return Text(f"UKUPNO: {int(z[:, 4].sum())}", style=STIL_NASLOV)


def dice_text(dice: NDArray[np.uint8], roll: int) -> Text:
    """Kockice s pozicijama: `Kockice:  [1] 2   [2] 5   [3] 5 …`."""
    t = Text("Kockice:  ")
    for i, d in enumerate(dice):
        if i > 0:
            t.append("   ")
        t.append(f"[{i + 1}]", style=STIL_OZNAKA)
        t.append(" ")
        t.append(str(int(d)), style=STIL_BODOVI)
    return t


def hints(obs: dict[str, Any], mask: NDArray[np.bool_]) -> Group:
    """Blok „Dopušteno”: bacanje, upisi s bodovima i najava (tekstovi iz CLI-01-DES)."""
    roll = int(obs["roll"])
    announced = int(obs["announced"])
    board = obs["board"]
    dice = []
    for d in obs["dice"]:
        dice.append(int(d))

    # dopuštene akcije razvrstane po vrsti
    ima_bacanje = False
    upisi = []
    ima_najavu = False
    for a in np.flatnonzero(mask):
        d = actions.decode(int(a))
        if d.kind == "reroll":
            ima_bacanje = True
        elif d.kind == "write":
            upisi.append(d)
        else:
            ima_najavu = True

    # prazna polja u stupcu najava, za popis „slobodno: …”
    prazna_najava = []
    for r in range(14):
        if board[3, r] == -1:
            prazna_najava.append(ROW_LABELS[r])

    retci: list[Text] = []

    # prisilna najava (P21): nema ni bacanja ni upisa, samo najava
    if not upisi and announced == -1:
        napomena = Text(UVLAKA)
        napomena.append("Ostao je samo stupac najava: najprije najavi polje (", STIL_NAPOMENA)
        napomena.append("n <redak>", STIL_PRIMJER)
        napomena.append(").", STIL_NAPOMENA)
        retci.append(napomena)
        retci += _prelomi(_oznaka("najava:"), _stavke(prazna_najava))
        return Group(Text("Dopušteno:", style=STIL_NASLOV), *retci)

    bacanje = _oznaka("bacanje:")
    if ima_bacanje:
        bacanje.append(f"još {3 - roll} (npr. ")
        bacanje.append("b 1 5", STIL_PRIMJER)
        bacanje.append(" ili ")
        bacanje.append("z 2 3 4", STIL_PRIMJER)
        bacanje.append(")")
    else:
        bacanje.append("nema više (3/3) — upiši rezultat")
    retci.append(bacanje)

    if announced != -1:
        naziv = ROW_LABELS[announced]
        upis = _oznaka("upis:")
        upis.append(f"najava {naziv} → ")
        upis.append(str(scoring.score(announced, dice)), STIL_BODOVI)
        retci.append(upis)

        napomena = Text(UVLAKA)
        napomena.append(f"Najavio si {naziv} — upiši ga sad (", STIL_NAPOMENA)
        napomena.append("u", STIL_PRIMJER)
        napomena.append(") ili baci ponovno.", STIL_NAPOMENA)
        retci.append(napomena)
        return Group(Text("Dopušteno:", style=STIL_NASLOV), *retci)

    retci += _upisi(upisi, dice)

    najava = _oznaka("najava:")
    if ima_najavu:
        najava.append("n <redak>", STIL_PRIMJER)
        najava.append(" — slobodno: ")
        if len(prazna_najava) == 14:
            najava.append("sva polja")
            retci.append(najava)
        else:
            retci += _prelomi(najava, _stavke(prazna_najava))
    elif not prazna_najava:
        najava.append("stupac najava je pun")
        retci.append(najava)
    else:
        najava.append("nije moguća (samo odmah nakon 1. bacanja)")
        retci.append(najava)
    return Group(Text("Dopušteno:", style=STIL_NASLOV), *retci)


def _oznaka(naziv: str) -> Text:
    """Početak retka bloka „Dopušteno”: uvlaka i oznaka poravnata na 9 znakova."""
    t = Text(UVLAKA)
    t.append(f"{naziv:<{SIRINA_OZNAKE}}", STIL_OZNAKA)
    return t


def _stavke(nazivi: list[str]) -> list[Text]:
    stavke = []
    for naziv in nazivi:
        stavke.append(Text(naziv))
    return stavke


def _polje_s_bodovima(redak: int, dice: list[int]) -> Text:
    """`tris → 23`, bodovi podebljano."""
    t = Text(f"{ROW_LABELS[redak]} → ")
    t.append(str(scoring.score(redak, dice)), STIL_BODOVI)
    return t


def _upisi(upisi: list[actions.ActionInfo], dice: list[int]) -> list[Text]:
    """Retci „upis”: dolje i gore u jednom retku, zatim slobodna kao popis polja s bodovima."""
    po_stupcu: dict[int, list[Text]] = {}
    for d in upisi:
        assert d.col is not None and d.row is not None
        po_stupcu.setdefault(d.col, []).append(_polje_s_bodovima(d.row, dice))

    retci: list[Text] = []
    # dolje i gore imaju najviše po jedno dopušteno polje (redoslijed D13)
    jedno = []
    for c in (0, 1):
        if c in po_stupcu:
            jedno.append(Text(f"{STUPCI[c]} ") + po_stupcu[c][0])
    if jedno:
        retci += _prelomi(_oznaka("upis:"), jedno, " · ")

    if 2 in po_stupcu:
        # prvi redak bloka nosi oznaku „upis:”, ostali samo uvlaku
        if retci:
            prefiks = Text(" " * (len(UVLAKA) + SIRINA_OZNAKE))
        else:
            prefiks = _oznaka("upis:")
        prefiks.append(f"{STUPCI[2]}: ")
        retci += _prelomi(prefiks, po_stupcu[2])
    return retci


def _prelomi(prefiks: Text, stavke: list[Text], sep: str = ", ") -> list[Text]:
    """`prefiks` + stavke odvojene s `sep`, prelomljene na `SIRINA_HINTOVA`.

    Nastavak je poravnat ispod prve stavke; stavka se nikad ne prelama na pola.
    """
    uvlaka = " " * len(prefiks)
    retci = []
    trenutni = prefiks.copy()
    prazan = True  # još nema stavke u trenutnom retku
    for i, stavka in enumerate(stavke):
        # separator ostaje na kraju retka, pa se broji uz stavku ispred njega
        if i < len(stavke) - 1:
            kraj = sep.rstrip()
        else:
            kraj = ""
        if not prazan and len(trenutni) + len(sep) + len(stavka) + len(kraj) > SIRINA_HINTOVA:
            trenutni.append(sep.rstrip())
            retci.append(trenutni)
            trenutni = Text(uvlaka)
            prazan = True
        if not prazan:
            trenutni.append(sep)
        trenutni.append_text(stavka)
        prazan = False
    retci.append(trenutni)
    return retci
