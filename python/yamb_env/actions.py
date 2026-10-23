"""Kodiranje akcija, isto kao u Rust jezgri (yamb-core/src/types.rs).

Svaka akcija je cijeli broj od 0 do 101 (N_ACTIONS = 102):

    =========  ==================  ======================================
    Akcija     Vrsta               Značenje
    =========  ==================  ======================================
    1 – 31     REROLL              maska kockica za ponovno bacanje,
                                   bit i = kockica i (0 se nikad ne smije)
    32 – 87    WRITE               upis u polje: 32 + col·14 + row
    88 – 101   ANNOUNCE            najava retka: 88 + row
    =========  ==================  ======================================

Stupci (col): 0 dolje, 1 gore, 2 slobodno, 3 najava.

Retci (row): 0–5 jedinice do šestice, 6 max, 7 min, 8 dva para, 9 tris,
10 skala, 11 full, 12 poker, 13 yamb.

Primjeri: 59 = WRITE(gore, yamb), 83 = WRITE(najava, tris),
97 = ANNOUNCE(tris).
"""

import operator
from dataclasses import dataclass
from typing import Literal

from yamb_env.errors import InvalidActionError


def _cijeli(x: int) -> int:
    """`x` kao Python `int` (prima i NumPy cijele brojeve); inače `InvalidActionError`."""
    try:
        return operator.index(x)
    except TypeError:
        raise InvalidActionError(f"očekivan cijeli broj, dobiveno {x!r}") from None


def reroll(mask: int) -> int:
    """Akcija REROLL: baci ponovno kockice čiji je bit u `mask` postavljen (1–31)."""
    mask = _cijeli(mask)
    if not 1 <= mask <= 31:
        raise InvalidActionError(f"neispravna maska {mask} (dopušteno 1-31)")
    return mask


def write(col: int, row: int) -> int:
    """Akcija WRITE: upis u polje (col, row); vraća 32 + col·14 + row."""
    col, row = _cijeli(col), _cijeli(row)
    if not 0 <= col <= 3 or not 0 <= row <= 13:
        raise InvalidActionError(f"neispravno polje ({col}, {row}) (stupac 0-3, redak 0-13)")
    return 32 + col * 14 + row


def announce(row: int) -> int:
    """Akcija ANNOUNCE: najava retka `row`; vraća 88 + row."""
    row = _cijeli(row)
    if not 0 <= row <= 13:
        raise InvalidActionError(f"neispravan redak {row} (dopušteno 0-13)")
    return 88 + row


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
STUPCI = ("dolje", "gore", "slobodni", "najavu")


@dataclass(frozen=True)
class ActionInfo:
    """Čitljiv opis akcije 1–101 (rezultat `decode`)."""

    kind: Literal["reroll", "write", "announce"]
    mask: int | None  # samo za reroll
    col: int | None  # samo za write
    row: int | None  # za write i announce
    label: str  # hrvatski opis, npr. "upiši full u slobodni"


def decode(a: int) -> ActionInfo:
    """Broj akcije -> `ActionInfo`; 0 i sve izvan 0–101 baca `InvalidActionError`."""
    a = _cijeli(a)
    if not 1 <= a <= 101:
        raise InvalidActionError(f"neispravna akcija {a} (dopušteno 1-101)")

    if a <= 31:
        pozicije = [i + 1 for i in range(5) if a & (1 << i)]
        label = "baci ponovno kockice " + ", ".join(str(p) for p in pozicije)
        return ActionInfo("reroll", mask=a, col=None, row=None, label=label)

    if a <= 87:
        col, row = divmod(a - 32, 14)
        label = f"upiši {RETCI[row]} u {STUPCI[col]}"
        return ActionInfo("write", mask=None, col=col, row=row, label=label)

    row = a - 88
    return ActionInfo("announce", mask=None, col=None, row=row, label=f"najavi {RETCI[row]}")
