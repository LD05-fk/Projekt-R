"""Neovisna Python referenca pravila Yamba (hr-5d-v1).

Napisana isključivo iz `dokumentacija/01-pravila.md` (P1–P39) i `breakdown/data-model.md`
(retci, stupci, kodiranje akcija, maska dopuštenih poteza), bez gledanja Rust koda i bez
uvoza `yamb_env`, kako bi dvije neovisne implementacije hvatale greške jedna drugoj.
Ovisi samo o standardnoj biblioteci i NumPyju. Koriste je diferencijalni testovi
(`tests/python/test_differential.py`), pa je namjerno jednostavna, a ne brza.
"""

from collections import Counter
from collections.abc import Sequence

import numpy as np
from numpy.typing import NDArray

RULES_VERSION = "hr-5d-v1"

N_ACTIONS = 102
N_COLS = 4
N_ROWS = 14

# stupci (P2)
DOWN, UP, FREE, ANNOUNCE = 0, 1, 2, 3

# retci (P1)
ONES, SIXES = 0, 5
MAX, MIN = 6, 7
TWO_PAIRS, TRIPS, STRAIGHT, FULL, POKER, YAMB = 8, 9, 10, 11, 12, 13

EMPTY = -1

IMENA_REDAKA = (
    "1", "2", "3", "4", "5", "6", "max", "min",
    "dva para", "tris", "skala", "full", "poker", "yamb",
)  # fmt: skip


# --- kodiranje akcija (data-model.md §Akcije) ---


def write_action(col: int, row: int) -> int:
    return 32 + col * N_ROWS + row


def announce_action(row: int) -> int:
    return 88 + row


def opis_akcije(a: int) -> str:
    """Čitljiv opis akcije za poruke pada, npr. `WRITE(1, 13)`."""
    if 1 <= a <= 31:
        return f"REROLL({a:#07b})"
    if 32 <= a <= 87:
        col, row = divmod(a - 32, N_ROWS)
        return f"WRITE({col}, {row})"
    if 88 <= a <= 101:
        return f"ANNOUNCE({a - 88})"
    return f"<{a}: nije akcija>"


# --- bodovanje polja (P23–P33) ---


def score(row: int, dice: Sequence[int]) -> int:
    """Bodovi upisa kockica `dice` (5 vrijednosti 1–6, bilo kojim redom) u redak `row`."""
    if not 0 <= row < N_ROWS:
        raise ValueError(f"redak mora biti 0–13, a je {row}")
    if len(dice) != 5 or any(not 1 <= d <= 6 for d in dice):
        raise ValueError(f"treba točno 5 kockica 1–6, a je {list(dice)}")

    zbroj = sum(dice)
    broj = Counter(dice)

    if row <= SIXES:  # P23
        v = row + 1
        return v * broj[v]
    if row in (MAX, MIN):  # P24, P25: uvijek zbroj svih 5
        return zbroj
    if row == TWO_PAIRS:  # P26, P32, P33: trojka sadrži par, vrijednosti različite
        parovi = [v for v, n in broj.items() if n >= 2]
        if len(parovi) == 2:
            a, b = parovi
            return 2 * a + 2 * b + 10
        return 0
    if row == TRIPS:  # P27, P33
        for v, n in broj.items():
            if n >= 3:
                return 3 * v + 20
        return 0
    if row == STRAIGHT:  # P28
        vrijednosti = set(dice)
        if vrijednosti == {1, 2, 3, 4, 5}:
            return 45
        if vrijednosti == {2, 3, 4, 5, 6}:
            return 50
        return 0
    if row == FULL:  # P29, P33: trojka v i par w, v ≠ w
        if sorted(broj.values()) == [2, 3]:
            return zbroj + 40
        return 0
    if row == POKER:  # P30, P33
        for v, n in broj.items():
            if n >= 4:
                return 4 * v + 50
        return 0
    # P31: yamb
    if len(broj) == 1:
        return 5 * dice[0] + 60
    return 0


# --- zbrojevi stupca (P34–P39) ---


def column_total(column: Sequence[int]) -> tuple[int, int, int, int, int]:
    """`(upper, bonus, middle, lower, total)` jednog stupca od 14 polja; -1 = prazno."""
    polja = [int(x) for x in column]
    if len(polja) != N_ROWS:
        raise ValueError(f"stupac mora imati 14 polja, a ima {len(polja)}")

    def upisano(r: int) -> int:
        return polja[r] if polja[r] != EMPTY else 0

    upper = sum(upisano(r) for r in range(ONES, SIXES + 1))  # P34
    bonus = 30 if upper >= 60 else 0  # P35
    # P36: tek kad su 1, max i min upisani; max ≤ min → 0
    if EMPTY in (polja[ONES], polja[MAX], polja[MIN]):
        middle = 0
    else:
        middle = max(0, (polja[MAX] - polja[MIN]) * polja[ONES])
    lower = sum(upisano(r) for r in range(TWO_PAIRS, YAMB + 1))  # P37
    return upper, bonus, middle, lower, upper + bonus + middle + lower  # P38


def column_totals(board: Sequence[Sequence[int]]) -> NDArray[np.int32]:
    """Zbrojevi za sva 4 stupca, oblik (4, 5): `upper, bonus, middle, lower, total`."""
    if len(board) != N_COLS:
        raise ValueError(f"ploča mora imati 4 stupca, a ima {len(board)}")
    return np.array([column_total(stupac) for stupac in board], dtype=np.int32)


def total(board: Sequence[Sequence[int]]) -> int:
    """Konačni rezultat (P39): zbroj zbrojeva sva 4 stupca."""
    return sum(column_total(stupac)[4] for stupac in board)


# --- dopušteni potezi (P6–P22, data-model.md §Dopušteni potezi) ---


def legal_mask(board: Sequence[Sequence[int]], roll: int, announced: int) -> NDArray[np.bool_]:
    """Maska dopuštenih akcija `bool[102]` za ploču, broj bacanja (1–3) i najavu (-1 = nema)."""
    b = [[int(x) for x in stupac] for stupac in board]
    roll, announced = int(roll), int(announced)
    maska = np.zeros(N_ACTIONS, dtype=np.bool_)

    if all(x != EMPTY for stupac in b for x in stupac):  # P9: kraj partije
        return maska

    if roll < 3:  # P6, P8: REROLL bilo kojeg nepraznog podskupa
        maska[1:32] = True

    if announced != EMPTY:  # P18: samo najavljeno polje, bacati se smije
        maska[write_action(ANNOUNCE, announced)] = True
        return maska

    prazni_najava = [r for r in range(N_ROWS) if b[ANNOUNCE][r] == EMPTY]

    # P21: svi stupci osim najave puni → nakon 1. bacanja mora se najaviti
    if all(b[c][r] != EMPTY for c in (DOWN, UP, FREE) for r in range(N_ROWS)):
        maska[:] = False
        if roll == 1:
            for r in prazni_najava:
                maska[announce_action(r)] = True
        return maska

    if roll == 1:  # P16, P17, P20
        for r in prazni_najava:
            maska[announce_action(r)] = True

    # P11: dolje samo prvo prazno polje odozgo
    for r in range(N_ROWS):
        if b[DOWN][r] == EMPTY:
            maska[write_action(DOWN, r)] = True
            break
    # P12: gore samo prvo prazno polje odozdo
    for r in reversed(range(N_ROWS)):
        if b[UP][r] == EMPTY:
            maska[write_action(UP, r)] = True
            break
    # P13: slobodna, bilo koje prazno polje
    for r in range(N_ROWS):
        if b[FREE][r] == EMPTY:
            maska[write_action(FREE, r)] = True
    # P14: u najavu se bez najave ne upisuje
    return maska
