"""Tekstualni prikaz ploče bez boja; koriste ga `YambEnv.render`, CLI i `yamb replay`."""

import numpy as np
from numpy.typing import ArrayLike, NDArray

from yamb_env import scoring

RETCI = (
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
)
STUPCI = ("dolje", "gore", "slobodna", "najava")
KRATKI_STUPCI = ("d", "g", "s", "n")
SIRINA_OZNAKE = len("zbroj donji")  # najdulja oznaka retka


def render_state(
    board: ArrayLike,
    dice: ArrayLike,
    roll: int,
    announced: int,
    *,
    highlight: tuple[int, int] | None = None,
    compact: bool = False,
    status: bool = True,
) -> str:
    """Ploča 14×4 sa zbrojevima, kockicama, bacanjem i najavom kao običan tekst.

    `status=False` završava retkom `UKUPNO: N`, bez kockica, bacanja i najave: CLI ih
    prikazuje sam (zaglavlje i kockice s pozicijama), pa se ne bi ispisivali dvaput.
    """
    ploca = np.asarray(board, dtype=np.int16)
    # z[c] = [upper, bonus, middle, lower, total] za stupac c
    z = scoring.column_totals(ploca)

    if compact:
        return _kompaktno(ploca, z, highlight)

    # širina stupca = naziv + po jedan razmak lijevo i desno (najmanje 5 za broj)
    sirine = [max(len(ime), 5) + 2 for ime in STUPCI]

    def rub(lijevo: str, spoj: str, desno: str) -> str:
        crte = ["─" * (SIRINA_OZNAKE + 2)] + ["─" * s for s in sirine]
        return lijevo + spoj.join(crte) + desno

    def redak(oznaka: str, celije: list[str]) -> str:
        dijelovi = [f" {oznaka:<{SIRINA_OZNAKE}} "]
        dijelovi += [f" {tekst:>{s - 2}} " for tekst, s in zip(celije, sirine, strict=True)]
        return "│" + "│".join(dijelovi) + "│"

    def polja(r: int) -> str:
        return redak(RETCI[r], [_celija(int(ploca[c, r]), (c, r) == highlight) for c in range(4)])

    def zbroj(oznaka: str, k: int) -> str:
        return redak(oznaka, [_celija(int(z[c, k]), False) for c in range(4)])

    crta = rub("├", "┼", "┤")
    redci = [rub("┌", "┬", "┐"), redak("", list(STUPCI)), crta]
    redci += [polja(r) for r in range(0, 6)]
    redci += [zbroj("zbroj 1–6", 0), zbroj("bonus", 1), crta]
    redci += [polja(r) for r in range(6, 8)]
    redci += [zbroj("srednji", 2), crta]
    redci += [polja(r) for r in range(8, 14)]
    redci += [zbroj("zbroj donji", 3), crta]
    redci += [zbroj("ukupno", 4), rub("└", "┴", "┘")]
    redci.append(f"UKUPNO: {int(z[:, 4].sum())}")
    if not status:
        return "\n".join(redci)

    redci.append("kockice: " + " ".join(str(int(d)) for d in np.asarray(dice)))
    redci.append(f"bacanje {roll}/3")
    redci.append("najava: " + ("—" if announced == -1 else RETCI[announced]))
    return "\n".join(redci)


def _celija(v: int, oznaci: bool) -> str:
    """Tekst jednog polja širine 5: prazno za -1, inače broj; `oznaci` dodaje "*"."""
    if v == -1:
        tekst = ""
    else:
        tekst = str(v)
    if oznaci:
        tekst = "*" + tekst
    return f"{tekst:>5}"


def _kompaktno(
    ploca: NDArray[np.int16], z: NDArray[np.int32], highlight: tuple[int, int] | None
) -> str:
    """Sažeti prikaz za više igrača (CLI-03): bez okvira, kockica i najave, ≤ 38 znakova."""

    def polja(r: int) -> str:
        celije = [_celija(int(ploca[c, r]), (c, r) == highlight) for c in range(4)]
        return f"{RETCI[r][:8]:<8}" + "".join(celije)

    def zbroj(oznaka: str, k: int) -> str:
        return f"{oznaka:<8}" + "".join(_celija(int(z[c, k]), False) for c in range(4))

    redci = [" " * 8 + "".join(f"{ime:>5}" for ime in KRATKI_STUPCI)]
    redci += [polja(r) for r in range(0, 6)]
    redci += [zbroj("gornji", 0), zbroj("bonus", 1)]
    redci += [polja(r) for r in range(6, 8)]
    redci += [zbroj("srednji", 2)]
    redci += [polja(r) for r in range(8, 14)]
    redci += [zbroj("donji", 3), zbroj("ukupno", 4)]
    return "\n".join(redci)
