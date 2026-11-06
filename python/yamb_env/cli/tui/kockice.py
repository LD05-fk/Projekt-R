"""Widget kockica: pet velikih kockica, gumb BACI i brojač bacanja."""

import random

from rich.text import Text
from textual import events
from textual.message import Message
from textual.widget import Widget

from yamb_env.cli.tui import boje
from yamb_env.cli.tui.efekti import animacije_ukljucene, velika_kockica
from yamb_env.cli.tui.model import Igra
from yamb_env.cli.tui.raspored import SIRINA_KOCKICE

praznina = " " * SIRINA_KOCKICE
REDAK_GUMBA = 7
TEKST_GUMBA = " BACI [razmak] "
SIRINA_REDKA = 5 * SIRINA_KOCKICE + 4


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
        self.vrtnja: dict[int, int] = {}

    def render(self) -> Text:

        izlaz = Text()
        kockice = self.igra.kockice()

        for r in range(6):
            for i in range(5):
                if i in self.vrtnja:
                    lice = velika_kockica(self.vrtnja[i])
                    stil = boje.PRIGUSENO
                else:
                    lice = velika_kockica(kockice[i])
                    stil = ""
                redci = [praznina] + lice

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

    def vrti(self, pozicije: list[int]) -> None:
        """Vrtnja nakon bacanja: kockice s pozicija 6 puta po 65 ms pokažu nasumično lice."""
        if not pozicije or not animacije_ukljucene():
            return

        self.koraci_vrtnje = 0

        def korak() -> None:
            if self.koraci_vrtnje == 6:
                self.vrtnja = {}
                timer.stop()
                self.refresh()
                return
            for pozicija in pozicije:
                self.vrtnja[pozicija] = random.randint(1, 6)
            self.koraci_vrtnje += 1
            self.refresh()

        timer = self.set_interval(0.065, korak)

    def on_click(self, event: events.Click) -> None:
        if event.y == REDAK_GUMBA and event.x < len(TEKST_GUMBA):
            self.post_message(self.Baci())
        elif event.y < 6 and event.x < SIRINA_REDKA:
            if event.x % (SIRINA_KOCKICE + 1) == SIRINA_KOCKICE:
                return
            i = event.x // (SIRINA_KOCKICE + 1)
            self.post_message(self.Zadrzi(i))
