"""Pomoćne funkcije za testove naredbi `yamb` (CLI-01, a kasnije i CLI-02 i CLI-03)."""

from typing import Any

from yamb_env.actions import decode

# kodovi koje ispisuje action_to_command (indeks = stupac odnosno redak)
KOD_STUPCA = ("d", "g", "s", "n")
KOD_RETKA = (
    "1",
    "2",
    "3",
    "4",
    "5",
    "6",
    "max",
    "min",
    "2p",
    "tris",
    "skala",
    "full",
    "poker",
    "yamb",
)


def action_to_command(action: int, obs: dict[str, Any]) -> str:
    """Obrnuto od `parse_command`: akcija -> naredba koju bi igrač upisao."""
    d = decode(action)

    if d.kind == "reroll":
        assert d.mask is not None
        pozicije = []
        for i in range(5):
            # bit i postavljen -> kockica na poziciji i + 1 se baca
            if d.mask & (1 << i):
                pozicije.append(str(i + 1))
        return "b " + " ".join(pozicije)

    assert d.row is not None
    if d.kind == "write":
        assert d.col is not None
        return f"u {KOD_STUPCA[d.col]} {KOD_RETKA[d.row]}"
    return f"n {KOD_RETKA[d.row]}"
