"""Naredba `yamb play`: čovjek igra partiju u terminalu."""

import sys
from typing import Annotated, Any

import numpy as np
import typer
from numpy.typing import NDArray
from rich.console import Console
from rich.text import Text

from yamb_env.actions import announce, decode, reroll, write
from yamb_env.cli import app, pokreni
from yamb_env.render import RETCI, STUPCI


class CommandError(Exception):
    """Neispravan unos; poruka je za korisnika (tekstovi iz CLI-01-DES)."""


STUPCI_KOD = {
    "d": 0,
    "dolje": 0,
    "g": 1,
    "gore": 1,
    "s": 2,
    "slobodna": 2,
    "n": 3,
    "najava": 3,
}
RETCI_KOD = {
    "1": 0,
    "2": 1,
    "3": 2,
    "4": 3,
    "5": 4,
    "6": 5,
    "max": 6,
    "min": 7,
    "2p": 8,
    "dva-para": 8,
    "t": 9,
    "tris": 9,
    "sk": 10,
    "skala": 10,
    "f": 11,
    "full": 11,
    "p": 12,
    "poker": 12,
    "y": 13,
    "yamb": 13,
}

STIL_PRIMJER = "cyan"
PORUKA_BEZ_TERMINALA = (
    "yamb play radi samo u terminalu: pokreni ga izravno, bez preusmjeravanja ulaza ili izlaza."
)


def parse_command(text: str, obs: dict[str, Any], mask: NDArray[np.bool_]) -> int:
    """Naredba igrača -> akcija 0–101; neispravan unos baca `CommandError`."""
    # "U  S  Tris " -> ["u", "s", "tris"]: mala slova, višak razmaka nestaje
    dijelovi = text.lower().split()
    if not dijelovi:
        raise CommandError("Nepoznata naredba „”. Upiši ? za pomoć.")

    naredba = dijelovi[0]  # npr. "b"
    argumenti = dijelovi[1:]  # npr. ["1", "5"]

    if naredba == "b":
        akcija = _baci(argumenti)
    elif naredba == "z":
        akcija = _zadrzi(argumenti)
    elif naredba == "u":
        akcija = _upisi(argumenti, obs)
    elif naredba == "n":
        akcija = announce(_redak(argumenti))
    else:
        raise CommandError(f"Nepoznata naredba „{naredba}”. Upiši ? za pomoć.")

    # Naredba je dobro napisana, ali potez možda nije dopušten u ovom trenutku
    # (npr. treće bacanje je već bilo). Tada objasni zašto, umjesto da igra pukne.
    if not mask[akcija]:
        raise CommandError(explain_illegal(akcija, obs))
    return akcija


def _maska_pozicija(argumenti: list[str]) -> int:
    """Pozicije kockica ("1", "5") -> broj u kojem svaka pozicija ima svoj bit.

    Kockica na poziciji 1 je bit 0 (vrijednost 1), pozicija 2 je bit 1 (vrijednost 2),
    pozicija 3 je bit 2 (4), pozicija 4 je bit 3 (8), pozicija 5 je bit 4 (16).
    Primjer: pozicije 1 i 5 -> 1 + 16 = 17.
    """
    maska = 0
    for argument in argumenti:
        # isdecimal, a ne isdigit: "²".isdigit() je True, ali int("²") baci ValueError
        if not argument.isdecimal():
            raise CommandError("Pozicije kockica su 1–5.")
        pozicija = int(argument)
        if pozicija < 1 or pozicija > 5:
            raise CommandError("Pozicije kockica su 1–5.")
        # "|" uključi bit; ista pozicija napisana dvaput ne smeta
        maska = maska | (1 << (pozicija - 1))
    return maska


def _baci(argumenti: list[str]) -> int:
    """`b P…`: baci ponovno kockice na navedenim pozicijama."""
    baci = _maska_pozicija(argumenti)
    if baci == 0:
        raise CommandError("Odaberi barem jednu kockicu za bacanje.")
    return reroll(baci)


def _zadrzi(argumenti: list[str]) -> int:
    """`z P…`: zadrži kockice na navedenim pozicijama, a baci sve ostale."""
    zadrzi = _maska_pozicija(argumenti)
    # 31 = 11111 u binarnom, tj. svih pet kockica. "^" okrene bitove:
    # zadržane kockice ispadnu, ostale ostanu označene za bacanje.
    baci = 31 ^ zadrzi
    if baci == 0:
        raise CommandError("Odaberi barem jednu kockicu za bacanje.")
    return reroll(baci)


def _upisi(argumenti: list[str], obs: dict[str, Any]) -> int:
    """`u`, `u dolje`, `u gore` ili `u STUPAC REDAK`: upis u polje."""
    najavljeno = int(obs["announced"])  # -1 znači da ništa nije najavljeno

    # samo "u": upiši u najavljeno polje
    if not argumenti:
        if najavljeno == -1:
            raise CommandError(
                "U stupac najava upisuje se samo najavljeno polje — najprije n <redak>."
            )
        return write(3, najavljeno)

    stupac = _stupac(argumenti[0])

    # "u dolje" / "u gore" bez retka: u tim stupcima je dopušteno samo jedno polje
    if len(argumenti) == 1 and (stupac == 0 or stupac == 1):
        redak = _sljedece_polje(obs["board"], stupac)
        if redak is None:
            # stupac je pun: zadnje polje stupca, pa explain_illegal kaže da je popunjeno
            if stupac == 0:
                redak = 13
            else:
                redak = 0
        return write(stupac, redak)

    # bez retka (npr. "u s") _redak javi „Nepoznat redak „””
    return write(stupac, _redak(argumenti[1:]))


def _sljedece_polje(board: NDArray[np.int16], stupac: int) -> int | None:
    """Prvo prazno polje stupca dolje (gledano odozgo) ili gore (gledano odozdo).

    `None` kad je stupac pun.
    """
    if stupac == 0:
        redoslijed = range(0, 14)  # 1, 2, …, yamb
    else:
        redoslijed = range(13, -1, -1)  # yamb, poker, …, 1

    for redak in redoslijed:
        if board[stupac, redak] == -1:  # -1 = prazno polje
            return redak
    return None


def _stupac(kod: str) -> int:
    """Kod stupca ("d", "gore", …) -> indeks 0–3."""
    if kod not in STUPCI_KOD:
        raise CommandError(
            f"Nepoznat stupac „{kod}”. Stupci: dolje (d), gore (g), slobodna (s), najava (n)."
        )
    return STUPCI_KOD[kod]


def _redak(argumenti: list[str]) -> int:
    """Kod retka ("tris", "2p", …) -> indeks 0–13; "dva para" iz dvije riječi postaje "dva-para"."""
    kod = "-".join(argumenti)
    if kod not in RETCI_KOD:
        raise CommandError(
            f"Nepoznat redak „{kod}”. Redci: 1–6, max, min, 2p, tris, skala, full, poker, yamb."
        )
    return RETCI_KOD[kod]


def explain_illegal(action: int, obs: dict[str, Any]) -> str:
    """Zašto je akcija nedopuštena, rečenicom iz CLI-01-DES (stanje 4).

    Provjere idu redom kojim ih igrač treba čuti; vraća se prva koja vrijedi.
    """
    # akcija 0 bila bi bacanje bez ijedne kockice (maska bez bitova)
    if action == 0:
        return "Odaberi barem jednu kockicu za bacanje."

    d = decode(action)
    board = obs["board"]
    roll = int(obs["roll"])
    najava = int(obs["announced"])  # -1 znači da ništa nije najavljeno

    # prisilna najava (D19): dolje, gore i slobodna su puni, a najave još nema
    prvi_tri_puni = True
    for stupac in range(3):
        for redak in range(14):
            if board[stupac, redak] == -1:
                prvi_tri_puni = False
    prisilna = prvi_tri_puni and najava == -1

    if prisilna and d.kind != "announce":
        return "Ostao je samo stupac najava: najprije najavi polje (npr. n tris)."

    if d.kind == "reroll":
        if roll == 3:
            return "Nema više bacanja (već 3/3) — upiši rezultat."

    if d.kind == "announce":
        assert d.row is not None  # najava uvijek ima redak; mypy to ne zna sam
        # imenuj ono što je već najavljeno, ne ono što igrač sad pokušava
        if najava != -1:
            return f"Već si najavio {RETCI[najava]}."
        if roll > 1:
            return "Najava je moguća samo odmah nakon 1. bacanja."
        if board[3, d.row] != -1:
            return _popunjeno(3, d.row, board)

    if d.kind == "write":
        assert d.col is not None and d.row is not None  # upis uvijek ima stupac i redak

        # najava je aktivna, a igrač piše u bilo koje polje osim najavljenog
        if najava != -1:
            if d.col != 3 or d.row != najava:
                naziv = RETCI[najava]
                return f"Najavio si {naziv} — moraš upisati u najava · {naziv} (naredba: u)."

        if d.col == 3 and najava == -1:
            return "U stupac najava upisuje se samo najavljeno polje — najprije n <redak>."

        if board[d.col, d.row] != -1:
            return _popunjeno(d.col, d.row, board)

        # polje je prazno, pa stupac nije pun i _sljedece_polje sigurno nađe polje
        if d.col == 0 or d.col == 1:
            sljedece = _sljedece_polje(board, d.col)
            assert sljedece is not None
            if d.row != sljedece:
                if d.col == 0:
                    smjer = "odozgo"
                else:
                    smjer = "odozdo"
                return (
                    f"U stupcu {STUPCI[d.col]} sljedeće je polje {RETCI[sljedece]} "
                    f"(stupac se puni redom {smjer})."
                )

    # Ovamo se dolazi samo ako se gornje provjere i pravila u Rustu raziđu.
    # Poruka ni tada ne smije biti prazna (Definition of Done).
    return f"Potez „{d.label}” sada nije dopušten."


def _popunjeno(stupac: int, redak: int, board: NDArray[np.int16]) -> str:
    """Poruka za polje koje već ima upisanu vrijednost, npr. „Polje slobodna · tris …”."""
    vrijednost = int(board[stupac, redak])
    return f"Polje {STUPCI[stupac]} · {RETCI[redak]} je već popunjeno ({vrijednost})."


@app.command("play")
def play(
    seed: Annotated[int | None, typer.Option("--seed", help="Seed partije.")] = None,
    unsorted: Annotated[
        bool, typer.Option("--unsorted", help="Kockice kako su pale, bez slaganja.")
    ] = False,
    tutorial: Annotated[
        bool, typer.Option("--tutorial", help="Pokaži tutorial na početku.")
    ] = False,
) -> None:
    """Odigraj partiju Yamba u terminalu."""
    # sučelje (Textual) treba pravi terminal i za tipke i za crtanje
    if not sys.stdin.isatty() or not sys.stdout.isatty():
        typer.echo(PORUKA_BEZ_TERMINALA, err=True)
        raise typer.Exit(2)

    pokreni(_igraj_tui, seed, unsorted, tutorial)


def _igraj_tui(seed: int | None, unsorted: bool, tutorial: bool) -> None:
    """Pokreni sučelje, a nakon izlaska ispiši rezultat ili prekid i izađi s pravim kodom."""
    from yamb_env.cli.tui.app import YambApp

    ishod = YambApp(seed, unsorted, tutorial).run()

    console = Console()

    if ishod is not None and ishod.kako == "kraj":
        console.print(f"Kraj partije! Konačni rezultat: {ishod.ukupno}", style="bold")
        console.print("Istu partiju ponovi s: ", end="")
        console.print(f"yamb play --seed {ishod.seed}", style=STIL_PRIMJER)
        return
    if ishod is not None:
        console.print(Text(f"Partija prekinuta (seed {ishod.seed}).", style="bold"))

    if ishod is not None and ishod.kako == "prekid":
        raise typer.Exit(0)
    raise typer.Exit(1)
