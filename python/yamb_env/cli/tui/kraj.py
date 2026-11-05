"""Ekran kraja partije: rezultat, upis imena i tablica rekorda."""

import os
from datetime import date

from rich.text import Text
from textual import events
from textual.app import ComposeResult
from textual.binding import Binding
from textual.containers import Vertical
from textual.message import Message
from textual.screen import ModalScreen
from textual.widgets import Input, Static

from yamb_env.cli.tui import boje
from yamb_env.cli.tui.podaci import Rekord, dodaj, mjesto, normaliziraj_ime

ZNAMENKE = {
    "0": ("█▀█", "█ █", "▀▀▀"),
    "1": ("▀█ ", " █ ", "▀▀▀"),
    "2": ("▀▀█", "█▀▀", "▀▀▀"),
    "3": ("▀▀█", "▀▀█", "▀▀▀"),
    "4": ("█ █", "▀▀█", "  ▀"),
    "5": ("█▀▀", "▀▀█", "▀▀▀"),
    "6": ("█▀▀", "█▀█", "▀▀▀"),
    "7": ("▀▀█", " █ ", " ▀ "),
    "8": ("█▀█", "█▀█", "▀▀▀"),
    "9": ("█▀█", "▀▀█", "▀▀▀"),
}


def velike_znamenke(broj: int) -> Text:
    redovi: list[list[str]] = [[], [], []]
    for znamenka in str(broj):
        for red, dio in zip(redovi, ZNAMENKE[znamenka], strict=True):
            red.append(dio)

    linije = []
    for red in redovi:
        linije.append(" ".join(red))
    return Text("\n".join(linije), style=f"bold {boje.BODOVI}")


class KrajScreen(ModalScreen[str]):
    """Vraća "nova", "ista" ili "izlaz" (dismiss)."""

    class Spremi(Message):
        """Ime je upisano: aplikacija sprema rekorde i zadnje ime."""

        def __init__(self, rekordi: list[Rekord], ime: str) -> None:
            super().__init__()
            self.rekordi = rekordi
            self.ime = ime

    BINDINGS = [
        Binding("enter", "zatvori('nova')", show=False),
        Binding("r", "zatvori('ista')", show=False),
        Binding("q", "zatvori('izlaz')", show=False),
    ]

    def __init__(
        self, ukupno: int, seed: int, prekinuto: bool, rekordi: list[Rekord], zadnje_ime: str
    ) -> None:
        super().__init__()
        self.ukupno = ukupno
        self.seed = seed
        self.prekinuto = prekinuto
        self.rekordi = rekordi
        self.zadnje_ime = zadnje_ime
        self.datum = date.today().isoformat()
        self.bljesak = 0

        if prekinuto:
            self.mjesto = None
        else:
            self.mjesto = mjesto(rekordi, ukupno)

        self.upis_imena = self.mjesto is not None

    def compose(self) -> ComposeResult:
        with Vertical(id="kraj"):
            if self.prekinuto:
                naslov = "PARTIJA PREKINUTA"
            else:
                naslov = "KRAJ PARTIJE"
            yield Static(Text(naslov, style=f"bold {boje.BODOVI}"))

            if self.prekinuto:
                natpis = Text("Prekinuta partija ne ulazi u rekorde.")
            elif len(self.rekordi) == 0:
                natpis = Text("Još nema rekorda, ovo je prvi!")
            elif self.mjesto == 0:
                natpis = Text("★ NEW HIGH SCORE ★", style=boje.BODOVI)
            elif self.mjesto is not None:
                natpis = Text(f"TOP 10 · {self.mjesto + 1}. MJESTO")
            else:
                najbolji = self.rekordi[0].bodovi
                natpis = Text(f"Rekord je {najbolji}. Probaj opet!", style=boje.PRIGUSENO)
            yield Static(natpis, id="natpis")

            yield Static(velike_znamenke(self.ukupno), id="rezultat")

            if self.upis_imena:
                yield Static("UPIŠI IME I PREZIME", id="upis_natpis")
                yield Static("▶", id="strelica")
                yield Input(id="ime", max_length=20, value=self.zadnje_ime)

            yield Static(tablica(self.rekordi, None), id="tablica")
            yield Static(
                Text("Enter nova partija · R ista partija · Q izlaz", style=boje.PRIGUSENO)
            )

    def on_mount(self) -> None:
        if self.upis_imena:
            self.query_one("#ime", Input).focus()
            self.query_one("#tablica").styles.display = "none"

        if os.environ.get("TEXTUAL_ANIMATIONS") != "none":
            self.set_interval(0.8, self.trepni)

    def trepni(self) -> None:
        elementi = []
        if self.upis_imena:
            elementi.append(self.query_one("#strelica"))
        if self.mjesto == 0:
            elementi.append(self.query_one("#natpis"))

        for element in elementi:
            if element.styles.visibility == "hidden":
                element.styles.visibility = "visible"
            else:
                element.styles.visibility = "hidden"

    def on_input_submitted(self, event: Input.Submitted) -> None:
        # Zaustavi poruku: inače je dobije i YambApp.on_input_submitted i ime izvrši kao naredbu.
        event.stop()
        self.spremi_ime(event.value)

    def on_key(self, event: events.Key) -> None:
        if event.key == "escape" and self.upis_imena:
            self.spremi_ime("")
            event.stop()

    def spremi_ime(self, tekst: str) -> None:
        ime = normaliziraj_ime(tekst)

        rekord = Rekord(ime=ime, bodovi=self.ukupno, seed=self.seed, datum=self.datum)
        self.rekordi, pozicija = dodaj(self.rekordi, rekord)
        self.mjesto = pozicija
        self.upis_imena = False

        self.post_message(self.Spremi(self.rekordi, ime))

        self.query_one("#upis_natpis").styles.display = "none"
        self.query_one("#strelica").styles.display = "none"
        self.query_one("#ime").styles.display = "none"
        prikaz = self.query_one("#tablica", Static)
        prikaz.update(tablica(self.rekordi, pozicija))
        prikaz.styles.display = "block"

        if os.environ.get("TEXTUAL_ANIMATIONS") != "none":
            self.bljesak = 0
            self.set_interval(0.5, self.bljesni, repeat=8)

    def bljesni(self) -> None:
        self.bljesak += 1
        if self.bljesak % 2 == 0:
            istaknuti = self.mjesto
        else:
            istaknuti = None
        self.query_one("#tablica", Static).update(tablica(self.rekordi, istaknuti))

    def action_zatvori(self, izbor: str) -> None:
        if self.upis_imena:
            return
        self.dismiss(izbor)


def tablica(rekordi: list[Rekord], novi: int | None) -> Text:
    if len(rekordi) == 0:
        return Text("Još nema rekorda, ovo je prvi!", style=boje.PRIGUSENO)

    tekst = Text()
    tekst.append(" #  ime                   bodovi  seed  datum\n", style=boje.PRIGUSENO)

    for i, rekord in enumerate(rekordi):
        godina, mjesec, dan = rekord.datum.split("-")
        datum = f"{dan}.{mjesec}.{godina}."

        redak = f"{i + 1: >2}. {rekord.ime:<20}  {rekord.bodovi:>6}  {rekord.seed:<4}  {datum}\n"

        if i == novi:
            tekst.append(redak, style=f"bold {boje.BODOVI}")
        else:
            tekst.append(redak)

    return tekst
