"""Aplikacija sučelja v2: spaja model, widgete i tipke."""

import random
from dataclasses import dataclass, replace

from rich.text import Text
from textual import events
from textual.app import App, ComposeResult
from textual.binding import Binding
from textual.containers import Horizontal, Vertical
from textual.screen import ModalScreen
from textual.widgets import Input, Static

from yamb_env.cli.render import ROW_LABELS
from yamb_env.cli.tui import boje
from yamb_env.cli.tui.efekti import animacije_ukljucene
from yamb_env.cli.tui.kockice import Kockice
from yamb_env.cli.tui.kraj import KrajScreen
from yamb_env.cli.tui.kucica import Kucica
from yamb_env.cli.tui.model import Igra, Upis
from yamb_env.cli.tui.ploca import Ploca
from yamb_env.cli.tui.podaci import (
    ANONIMNO,
    Postavke,
    Rekord,
    spremi_postavke,
    spremi_rekorde,
    ucitaj_postavke,
    ucitaj_rekorde,
)
from yamb_env.cli.tui.tutorial import TutorialScreen
from yamb_env.cli.tui.yamb_efekt import YambEfektScreen
from yamb_env.render import STUPCI


@dataclass(frozen=True)
class Ishod:
    seed: int
    ukupno: int
    kako: str  # "kraj", "prekid" ili "ctrl+c"


class PomocScreen(ModalScreen[None]):
    BINDINGS = [
        Binding("escape", "dismiss", show=False),
        Binding("question_mark", "dismiss", show=False),
    ]

    def compose(self) -> ComposeResult:
        redci = [
            ("← ↑ ↓ →, pomak miša", "pomakni kursor (miš: kursor na polje pod mišem)"),
            ("Enter, klik na polje", "najavi ili upiši polje pod kursorom"),
            ("1–5, klik na kockicu", "zadrži ili pusti kockicu na toj poziciji"),
            ("Space, R, klik na BACI", "baci kockice koje nisu zadržane"),
            ("N", "najavi redak pod kursorom"),
            (": ili /", "otvori redak za naredbe (Enter izvrši, Esc zatvori)"),
            ("?", "pomoć"),
            ("T", "tutorial"),
            ("Q", "prekid partije"),
            ("Ctrl+C", "odmah izlazi"),
        ]

        tekst = Text()
        for tipka, opis in redci:
            tekst.append(tipka.ljust(24), style=boje.DOLJE)
            tekst.append(opis + "\n")

        tekst.append("\nEsc ili ? zatvara pomoć.", style=boje.PRIGUSENO)

        yield Static(tekst)


class YambApp(App[Ishod]):
    ALLOW_SELECT = False
    CSS_PATH = "yamb.tcss"
    BINDINGS = [
        Binding("up", "pomak(0, -1)", show=False),
        Binding("down", "pomak(0, 1)", show=False),
        Binding("left", "pomak(-1, 0)", show=False),
        Binding("right", "pomak(1, 0)", show=False),
        Binding("enter", "primarna", show=False),
        Binding("1", "zadrzi(0)", show=False),
        Binding("2", "zadrzi(1)", show=False),
        Binding("3", "zadrzi(2)", show=False),
        Binding("4", "zadrzi(3)", show=False),
        Binding("5", "zadrzi(4)", show=False),
        Binding("space,r", "baci", show=False),
        Binding("n", "najavi", show=False),
        Binding("colon,slash", "otvori_naredbu", show=False),
        Binding("question_mark", "pomoc", show=False),
        Binding("q", "prekid", show=False),
        Binding("ctrl+c", "izlaz_odmah", show=False, priority=True),
        Binding("t", "tutorial", show=False),
    ]

    def __init__(self, seed: int | None, unsorted: bool, tutorial: bool = False) -> None:
        super().__init__()
        self.unsorted = unsorted
        self.igra = Igra(seed, unsorted)
        self.tutorial = tutorial
        self.rekordi: list[Rekord] = []
        self.postavke = Postavke()
        self.prekinuto = False
        self.prikazano_ukupno = 0
        self.rng = random.Random()

    def compose(self) -> ComposeResult:
        with Vertical(id="okvir"):
            yield Static(id="zaglavlje")
            with Horizontal(id="glavni"):
                yield Ploca(self.igra)
                with Vertical(id="desno"):
                    yield Kockice(self.igra)
                    yield Kucica(id="kucica")
            yield Static(id="zadnje")
            yield Static(id="poruka")
            yield Static(id="podsjetnik")
            yield Input(id="naredba", placeholder="naredba, npr. z 1 2 3 · u s full · Esc zatvara")

    def on_mount(self) -> None:
        self.query_one("#podsjetnik", Static).update(": naredba · ? pomoć")
        self.osvjezi()

        self.rekordi, poruka_rekordi = ucitaj_rekorde()
        self.postavke, poruka_postavke = ucitaj_postavke()

        if poruka_rekordi is not None:
            self.javi(poruka_rekordi)
        if poruka_postavke is not None:
            self.javi(poruka_postavke)
        if self.tutorial or not self.postavke.tutorial_viden:
            self.action_tutorial()

    def osvjezi(self) -> None:
        """Nakon svake promjene: zaglavlje, ploča, kockice, kućica i Zadnje."""
        obs = self.igra.obs
        potez = int(obs["turn"]) + 1
        bacanje = int(obs["roll"])
        najavljeno = int(obs["announced"])

        lijevo = Text(
            f"YAMB · seed {self.igra.seed} · potez {potez}/56 · bacanje {bacanje}/3 · najava: "
        )
        if najavljeno == -1:
            lijevo.append("-")
        else:
            lijevo.append(ROW_LABELS[najavljeno], style=boje.BODOVI)

        desno = Text("UKUPNO ")
        desno.append(str(self.prikazano_ukupno), style=boje.BODOVI)

        razmak = 120 - len(lijevo) - len(desno)
        zaglavlje = lijevo
        zaglavlje.append(" " * razmak)
        zaglavlje.append_text(desno)

        self.query_one("#zaglavlje", Static).update(zaglavlje)

        self.query_one(Ploca).refresh()
        self.query_one(Kockice).refresh()

        stupac, _ = self.igra.kursor
        self.query_one(Kucica).prikazi(self.igra.opis_polja(), boje.BOJE_STUPACA[stupac])

        zadnje = self.igra.zadnje or "-"
        self.query_one("#zadnje", Static).update(f"Zadnje: {zadnje}")

    def javi(self, tekst: str | None, dobro: bool = False) -> None:
        """Redak poruke: greška crveno s "✗ ", dobra vijest zeleno, None briše."""
        if tekst is None:
            self.query_one("#poruka", Static).update("")
            return
        if dobro:
            poruka = Text(tekst, style=boje.SLOBODNA)
        else:
            poruka = Text("✗ " + tekst, style=boje.GRESKA)

        self.query_one("#poruka", Static).update(poruka)

    def obradi(self, rezultat: Upis | str | None) -> None:
        """Zajednički nastavak svake radnje: poruka, osvježavanje, kraj partije."""
        if isinstance(rezultat, str):
            self.javi(rezultat)
        else:
            self.javi(None)

        self.osvjezi()

        if isinstance(rezultat, Upis):
            if rezultat.redak == 13 and rezultat.bodovi > 0:
                self.pokazi_yamb(rezultat)
            elif rezultat.kraj:
                self.pokazi_kraj(False)

    def pokazi_yamb(self, rezultat: Upis) -> None:
        broj = (rezultat.bodovi - 60) // 5
        podnaslov = Text("YAMB U STUPCU " + STUPCI[rezultat.stupac].upper() + " · ")
        podnaslov.append(f"+{rezultat.bodovi}", style=boje.BODOVI)

        def nakon_efekta(_: None) -> None:
            if rezultat.kraj:
                self.pokazi_kraj(False)

        def otvori() -> None:
            self.push_screen(YambEfektScreen(podnaslov, broj, self.rng), nakon_efekta)

        self.set_timer(0.35, otvori)

    def obradi_s_animacijom(
        self, prije: list[int], polje: tuple[int, int], rezultat: Upis | str | None
    ) -> None:
        poslije = self.igra.kockice()
        promijenjene = []
        for i in range(5):
            if prije[i] != poslije[i]:
                promijenjene.append(i)
        if promijenjene and not isinstance(rezultat, Upis):
            self.query_one(Kockice).vrti(promijenjene)

        ploca = self.query_one(Ploca)
        stupac, redak = polje
        if isinstance(rezultat, str) and int(self.igra.obs["board"][stupac, redak]) == -1:
            ploca.pokreni(polje, "tresi")
        if isinstance(rezultat, Upis):
            mjesto = (rezultat.stupac, rezultat.redak)
            if rezultat.stupac == 3 and rezultat.bodovi == 0:
                ploca.pokreni(mjesto, "tresi")
            else:
                ploca.pokreni(mjesto, "bljesak")

            if rezultat.bonus:
                for redak_linije in range(6):
                    polje_linije = (rezultat.stupac, redak_linije)
                    ploca.pokreni(polje_linije, "linija", kasnjenje=0.07 * redak_linije)
            self.pokreni_brojac()

        self.obradi(rezultat)

        if isinstance(rezultat, Upis):
            self.poruka_upisa(rezultat)

    def poruka_upisa(self, rezultat: Upis) -> None:
        naziv = ROW_LABELS[rezultat.redak]
        dobra = False

        if rezultat.stupac == 3:
            if rezultat.bodovi > 0:
                self.javi(f"Najava uspjela: {naziv} +{rezultat.bodovi}", dobro=True)
                dobra = True
            else:
                self.javi(f"Najava nije uspjela: {naziv} 0")

        if rezultat.bonus:
            self.javi(f"BONUS +30 u stupcu {STUPCI[rezultat.stupac]}!", dobro=True)
            dobra = True
        if dobra:
            self.set_timer(2.2, self.obrisi_poruku)

    def obrisi_poruku(self) -> None:
        self.javi(None)

    def pokreni_brojac(self) -> None:
        staro = self.prikazano_ukupno
        novi = self.igra.ukupno()
        if not animacije_ukljucene():
            self.prikazano_ukupno = novi
            return

        koraci = 0

        def korak() -> None:
            nonlocal koraci
            koraci = koraci + 1
            self.prikazano_ukupno = staro + (novi - staro) * koraci // 12
            self.osvjezi()
            if koraci == 12:
                timer.stop()

        timer = self.set_interval(0.04, korak)

    def action_pomak(self, dx: int, dy: int) -> None:
        # Binding "up" poziva action_pomak(0, -1): Textual sam pročita argumente iz teksta.
        self.igra.pomakni(dx, dy)
        self.osvjezi()

    def action_primarna(self) -> None:
        prije = self.igra.kockice()
        polje = self.igra.kursor
        rezultat = self.igra.primarna()
        self.obradi_s_animacijom(prije, polje, rezultat)

    def action_zadrzi(self, i: int) -> None:
        prije = self.igra.kockice()
        polje = self.igra.kursor
        rezultat = self.igra.zadrzi(i)
        self.obradi_s_animacijom(prije, polje, rezultat)

    def action_baci(self) -> None:
        prije = self.igra.kockice()
        polje = self.igra.kursor
        rezultat = self.igra.baci()
        self.obradi_s_animacijom(prije, polje, rezultat)

    def action_najavi(self) -> None:
        self.obradi(self.igra.najavi())

    def on_ploca_klik(self, poruka: Ploca.Klik) -> None:
        self.action_primarna()

    def on_ploca_kursor(self, poruka: Ploca.Kursor) -> None:
        self.osvjezi()

    def on_kockice_zadrzi(self, poruka: Kockice.Zadrzi) -> None:
        self.action_zadrzi(poruka.i)

    def on_kockice_baci(self, poruka: Kockice.Baci) -> None:
        self.action_baci()

    def action_prekid(self) -> None:
        self.pokazi_kraj(True)

    def action_izlaz_odmah(self) -> None:
        self.exit(Ishod(self.igra.seed, self.igra.ukupno(), "ctrl+c"))

    def action_otvori_naredbu(self) -> None:
        self.screen.add_class("-naredba")
        redak = self.query_one("#naredba", Input)
        redak.value = ""
        redak.focus()

    def zatvori_naredbu(self) -> None:
        self.screen.remove_class("-naredba")
        self.query_one(Ploca).focus()

    def on_input_submitted(self, event: Input.Submitted) -> None:
        tekst = event.value.strip().lower()
        self.zatvori_naredbu()

        if tekst == "":
            return
        if tekst == "?":
            self.action_pomoc()
        elif tekst == "q":
            self.action_prekid()
        else:
            prije = self.igra.kockice()
            polje = self.igra.kursor
            rezultat = self.igra.naredba(tekst)
            self.obradi_s_animacijom(prije, polje, rezultat)

    def on_key(self, event: events.Key) -> None:
        if event.key == "escape" and self.screen.has_class("-naredba"):
            self.zatvori_naredbu()
            event.stop()

    def action_pomoc(self) -> None:
        self.push_screen(PomocScreen())

    def check_action(self, action: str, parameters: tuple[object, ...]) -> bool | None:
        """Dok je otvoren ekran kraja, tipke igre (razmak, strelice, ...) ne rade na ploči."""
        if isinstance(self.screen, KrajScreen) and action != "izlaz_odmah":
            return False
        return True

    def pokazi_kraj(self, prekinuto: bool) -> None:
        self.prekinuto = prekinuto

        ekran = KrajScreen(
            self.igra.ukupno(), self.igra.seed, prekinuto, self.rekordi, self.postavke.zadnje_ime
        )

        self.push_screen(ekran, self.nakon_kraja)

    def on_kraj_screen_spremi(self, poruka: KrajScreen.Spremi) -> None:
        self.rekordi = poruka.rekordi
        spremi_rekorde(self.rekordi)

        if poruka.ime != ANONIMNO:
            self.postavke = replace(self.postavke, zadnje_ime=poruka.ime)
            spremi_postavke(self.postavke)

    def nakon_kraja(self, izbor: str | None) -> None:
        if izbor == "nova":
            self.nova_partija(None)
        elif izbor == "ista":
            self.nova_partija(self.igra.seed)
        elif izbor == "izlaz":
            if self.prekinuto:
                kako = "prekid"
            else:
                kako = "kraj"
            self.exit(Ishod(self.igra.seed, self.igra.ukupno(), kako))

    def nova_partija(self, seed: int | None) -> None:
        self.igra = Igra(seed, self.unsorted)

        self.query_one(Ploca).igra = self.igra
        self.query_one(Kockice).igra = self.igra

        self.prikazano_ukupno = 0
        self.javi(None)
        self.osvjezi()

    def action_tutorial(self) -> None:
        self.push_screen(TutorialScreen(), self.nakon_tutoriala)

    def nakon_tutoriala(self, _: None) -> None:
        if not self.postavke.tutorial_viden:
            self.postavke = replace(self.postavke, tutorial_viden=True)
            spremi_postavke(self.postavke)
