"""Widget ploče: okvir 14 × 4 sa zbrojevima, kursor, sirena i miš."""

import time

from rich.style import Style
from rich.text import Text
from textual import events
from textual.message import Message
from textual.widget import Widget

from yamb_env import scoring
from yamb_env.cli.render import ROW_LABELS
from yamb_env.cli.tui import boje
from yamb_env.cli.tui.efekti import animacije_ukljucene
from yamb_env.cli.tui.model import Igra
from yamb_env.cli.tui.raspored import OZNAKA, STUPAC, VISINA_POLJA, redci_ploce
from yamb_env.render import STUPCI

OZNAKE_ZBROJEVA = ("zbroj 1–6", "bonus", "srednji", "zbroj donji", "ukupno")


class Ploca(Widget):
    can_focus = True

    class Klik(Message):
        """Klik na polje: aplikacija izvodi glavnu radnju (Igra.primarna)."""

    class Kursor(Message):
        """Miš je pomaknuo kursor: aplikacija osvježava kućicu."""

    def __init__(self, igra: Igra) -> None:
        super().__init__(id="ploca")
        self.igra = igra
        self.efekti: dict[tuple[int, int], tuple[str, float]] = {}

    def on_mount(self) -> None:
        self.set_interval(1 / 30, self.refresh)

    def render(self) -> Text:
        """Cijela ploča kao Rich Text, redak po redak prema redci_ploce."""
        obs = self.igra.obs
        kockice = self.igra.kockice()
        z = scoring.column_totals(obs["board"])
        if animacije_ukljucene():
            t = time.monotonic()
        else:
            t = 0.6
        izlaz = Text()

        redci = redci_ploce()
        rub = Style(color=boje.OKVIR)
        najavljeni = int(obs["announced"])
        kursor_stupac, kursor_redak = self.igra.kursor

        for broj_retka, (vrsta, indeks) in enumerate(redci):
            if vrsta == "crta":
                if broj_retka == 0:
                    lijevo, spoj, desno = "┌", "┬", "┐"
                elif broj_retka == len(redci) - 1:
                    lijevo, spoj, desno = "└", "┴", "┘"
                else:
                    lijevo, spoj, desno = "├", "┼", "┤"

                stupci = ["─" * STUPAC] * 4
                tekst = lijevo + "─" * OZNAKA + spoj + spoj.join(stupci) + desno
                izlaz.append(tekst + "\n", style=rub)

            elif vrsta == "naslov":
                izlaz.append("│" + " " * OZNAKA + "│", style=rub)
                for c in range(4):
                    izlaz.append(
                        STUPCI[c].center(STUPAC),
                        style=Style(color=boje.BOJE_STUPACA[c], bold=True),
                    )
                    izlaz.append("│", style=rub)
                izlaz.append("\n")

            elif vrsta == "polje":
                redak = indeks
                for linija in range(VISINA_POLJA):
                    if linija == 0:
                        oznaka = ROW_LABELS[redak]
                    else:
                        oznaka = ""
                    izlaz.append(
                        "│",
                        style=rub,
                    )
                    izlaz.append(
                        oznaka.ljust(OZNAKA),
                        style=Style(color=boje.BODOVI, bold=(najavljeni == redak)),
                    )
                    izlaz.append("│", style=rub)

                    for c in range(4):
                        v = int(obs["board"][c, redak])
                        moze_upis = self.igra.dopusten_upis(c, redak)
                        moze_najava = c == 3 and self.igra.moze_najava(redak)

                        boja_teksta = boje.TEKST
                        podebljano = False
                        if v != -1:
                            tekst = str(v)
                            if v == 0:
                                boja_teksta = boje.PRIGUSENO
                            if self.igra.zadnji_upis == (c, redak):
                                boja_teksta = boje.SVIJETLO
                                podebljano = True
                        elif moze_upis:
                            tekst = f"+{scoring.score(redak, kockice)}"
                            boja_teksta = boje.BOJE_STUPACA[c]
                        elif moze_najava:
                            tekst = "najavi"
                            boja_teksta = boje.BOJE_STUPACA[c]
                        else:
                            tekst = ""

                        if linija == 1:
                            tekst = ""
                        sadrzaj = tekst.rjust(STUPAC - 1) + " "
                        bijelo, pomak = self.stanje_efekta((c, redak), t)
                        if pomak == -1:
                            sadrzaj = sadrzaj[1:] + " "
                        elif pomak == 1:
                            sadrzaj = " " + sadrzaj[:-1]

                        if bijelo:
                            stil = Style(color=boje.TINTA, bold=True, bgcolor=boje.SVIJETLO)
                            izlaz.append(sadrzaj, style=stil)
                        elif (c, redak) == (kursor_stupac, kursor_redak):
                            stil = Style(color=boje.TINTA, bold=True)
                            if moze_upis or moze_najava:
                                for k, znak in enumerate(sadrzaj):
                                    pozadina = boje.boja_sirene(boje.BOJE_STUPACA[c], k, STUPAC, t)
                                    izlaz.append(znak, style=stil + Style(bgcolor=pozadina))
                            else:
                                izlaz.append(sadrzaj, style=stil + Style(bgcolor=boje.PRIGUSENO))
                        elif c == 3 and najavljeni == redak:
                            pozadina = boje.pomijesaj(boje.BODOVI, boje.POZADINA, 0.78)
                            izlaz.append(
                                sadrzaj,
                                style=Style(color=boja_teksta, bold=podebljano, bgcolor=pozadina),
                            )
                        else:
                            izlaz.append(sadrzaj, style=Style(color=boja_teksta, bold=podebljano))
                        izlaz.append("│", style=rub)
                    izlaz.append("\n")

            else:
                izlaz.append("│", style=rub)
                izlaz.append(
                    OZNAKE_ZBROJEVA[indeks].ljust(OZNAKA), style=Style(color=boje.PRIGUSENO)
                )
                izlaz.append("│", style=rub)
                for c in range(4):
                    iznos = int(z[c][indeks])
                    boja_teksta = boje.TEKST
                    if indeks in (1, 2) and iznos > 0:
                        boja_teksta = boje.SLOBODNA
                    izlaz.append(
                        str(iznos).rjust(STUPAC - 1) + " ",
                        style=Style(color=boja_teksta, bold=(vrsta == "ukupno")),
                    )
                    izlaz.append("│", style=rub)
                izlaz.append("\n")

        return izlaz

    def pokreni(self, polje: tuple[int, int], vrsta: str, kasnjenje: float = 0.0) -> None:
        """Pokreni efekt "bljesak", "tresi" ili "linija" na polju (stupac, redak)."""
        if not animacije_ukljucene():
            return

        self.efekti[polje] = (vrsta, time.monotonic() + kasnjenje)

    def stanje_efekta(self, polje: tuple[int, int], t: float) -> tuple[bool, int]:
        """Za render: (bijela pozadina?, pomak sadržaja u znakovima) za polje u trenutku t."""
        if polje not in self.efekti:
            return (False, 0)

        vrsta, pocetak = self.efekti[polje]
        proteklo = t - pocetak
        if proteklo < 0:
            return (False, 0)

        if vrsta == "bljesak":
            if proteklo >= 1.0:
                del self.efekti[polje]
                return (False, 0)
            faza = int(proteklo // 0.25)
            return (faza % 2 == 0, 0)

        if vrsta == "tresi":
            if proteklo >= 0.27:
                del self.efekti[polje]
                return (False, 0)
            faza = int(proteklo // 0.09)
            if faza == 0:
                return (False, -1)
            if faza == 1:
                return (False, 1)
            return (False, 0)

        if proteklo >= 0.9:
            del self.efekti[polje]
            return (False, 0)
        faza = int(proteklo // 0.15)
        return (faza % 2 == 0, 0)

    def celija_na(self, x: int, y: int) -> tuple[int, int] | None:
        """(stupac, redak) polja na položaju (x, y) unutar widgeta, ili None."""
        if x < OZNAKA + 2:
            return None
        pomak = x - (OZNAKA + 2)
        c = pomak // (STUPAC + 1)
        if pomak % (STUPAC + 1) == STUPAC:
            return None
        if c < 0 or c > 3:
            return None

        vrh = 0
        for vrsta, indeks in redci_ploce():
            if vrsta == "polje":
                visina = VISINA_POLJA
            else:
                visina = 1
            if vrh <= y <= vrh + visina - 1:
                if vrsta == "polje":
                    return (c, indeks)
                return None
            vrh = vrh + visina
        return None

    def on_mouse_move(self, event: events.MouseMove) -> None:
        polje = self.celija_na(event.x, event.y)
        if polje is not None and polje != self.igra.kursor:
            self.igra.kursor = polje
            self.refresh()
            self.post_message(self.Kursor())

    def on_click(self, event: events.Click) -> None:
        polje = self.celija_na(event.x, event.y)
        if polje is None:
            return
        self.igra.kursor = polje
        self.post_message(self.Klik())
