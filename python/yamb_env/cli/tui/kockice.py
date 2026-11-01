"""Widget kockica: pet velikih kockica, gumb BACI i brojač bacanja."""

from rich.text import Text
from textual import events
from textual.message import Message
from textual.widget import Widget

from yamb_env.cli.tui import boje
from yamb_env.cli.tui.model import Igra
from yamb_env.cli.tui.raspored import SIRINA_KOCKICE

praznina = " " * SIRINA_KOCKICE
REDAK_GUMBA = 7
TEKST_GUMBA = " BACI [razmak] "
SIRINA_REDKA = 5 * SIRINA_KOCKICE + 4

TOCKICE = {
    1: (4,),
    2: (0, 8),
    3: (0, 4, 8),
    4: (0, 2, 6, 8),
    5: (0, 2, 4, 6, 8),
    6: (0, 2, 3, 5, 6, 8),
}


def velika_kockica(v: int) -> list[str]:
    """Pet redaka velike kockice, npr. za 5: ╭───────╮ │ ●   ● │ │   ●   │ │ ●   ● │ ╰───────╯."""
    redci = ["╭" + "─" * 7 + "╮"]
    for m in range(3):
        znakovi = []
        for s in range(3):
            mjesto = m * 3 + s
            if mjesto in TOCKICE[v]:
                znakovi.append("●")
            else:
                znakovi.append(" ")
        redak = "│ " + " ".join(znakovi) + " │"
        redci.append(redak)
    redci.append("╰" + "─" * 7 + "╯")
    return redci


class Kockice(Widget):
    class Zadrzi(Message):
        def __init__(self, i: int) -> None:
            super().__init__()
            self.i = i

    class Baci(Message):
        """Klik na BACI."""

    def __init__(self, igra: Igra) -> None:
        super().__init__(id="kockice")
        self.igra = igra

    def render(self) -> Text:

        izlaz = Text()
        kockice = self.igra.kockice()

        for r in range(6):
            for i in range(5):
                lice = velika_kockica(kockice[i])
                redci = [praznina] + lice
                stil = ""

                if self.igra.zadrzane[i]:
                    redci = lice + [praznina]
                    stil = f"bold {boje.BODOVI}"

                izlaz.append(redci[r], style=stil)
                if i < 4:
                    izlaz.append(" ")
            izlaz.append("\n")

        for i in range(5):
            if self.igra.zadrzane[i]:
                izlaz.append(f"[{i + 1}] zadrž.", style=f"bold {boje.BODOVI}")
            else:
                izlaz.append(f"[{i + 1}]".ljust(10))
        izlaz.append("\n")

        bacanje = int(self.igra.obs["roll"])
        if self.igra.moze_bacati():
            stil_gumba = f"bold {boje.TINTA} on {boje.BODOVI}"
        else:
            stil_gumba = boje.PRIGUSENO

        izlaz.append(" BACI [razmak] ", style=stil_gumba)

        izlaz.append(" bacanja ")
        for k in range(3):
            if k < bacanje:
                izlaz.append("■")
            else:
                izlaz.append("□")
        izlaz.append(f" {bacanje}/3")
        return izlaz

    def on_click(self, event: events.Click) -> None:
        if event.y == REDAK_GUMBA and event.x < len(TEKST_GUMBA):
            self.post_message(self.Baci())
        elif event.y < 6 and event.x < SIRINA_REDKA:
            if event.x % (SIRINA_KOCKICE + 1) == SIRINA_KOCKICE:
                return
            i = event.x // (SIRINA_KOCKICE + 1)
            self.post_message(self.Zadrzi(i))
