"""Ekran YAMB! animacije."""

import random
import time

from rich.style import Style
from rich.text import Text
from textual import events
from textual.app import ComposeResult
from textual.screen import ModalScreen
from textual.widgets import Static

from yamb_env.cli.tui.efekti import DIZAJNI, TRAJANJE_MS, Mreza, animacije_ukljucene


def u_tekst(m: Mreza) -> Text:
    tekst = Text()

    for y, redak in enumerate(m):
        for celija in redak:
            if celija is None:
                tekst.append(" ")
            else:
                znak, boja = celija
                tekst.append(znak, Style(color=boja))
        if y < len(m) - 1:
            tekst.append("\n")

    return tekst


class YambEfektScreen(ModalScreen[None]):
    def __init__(self, podnaslov: Text, broj: int, rng: random.Random) -> None:
        super().__init__()
        self.dizajn = rng.choice(DIZAJNI)
        self.stanje = self.dizajn.pripremi(broj, rng)
        self.podnaslov = podnaslov
        self.pocetak = time.monotonic()

    def compose(self) -> ComposeResult:
        yield Static(id="efekt")
        yield Static(self.podnaslov, id="efekt-pod")
        yield Static("bilo koja tipka ili klik za nastavak", id="efekt-uputa")

    def on_mount(self) -> None:
        if animacije_ukljucene():
            self.set_interval(1 / 30, self.crtaj)
            self.set_timer(TRAJANJE_MS / 1000, self.zatvori)
        else:
            zavrsna = self.dizajn.slicica(100_000, self.stanje)
            self.query_one("#efekt", Static).update(u_tekst(zavrsna))
            self.set_timer(6, self.zatvori)

    def crtaj(self) -> None:
        proslo = (time.monotonic() - self.pocetak) * 1000
        slicica = self.dizajn.slicica(proslo, self.stanje)
        self.query_one("#efekt", Static).update(u_tekst(slicica))

    def on_key(self, event: events.Key) -> None:
        event.stop()
        self.dismiss()

    def on_click(self, event: events.Click) -> None:
        self.dismiss()

    def zatvori(self) -> None:
        self.dismiss()
