"""Aplikacija za gledanje partije igrača u sučelju v2 (`yamb watch`)."""

from textual.binding import Binding
from textual.timer import Timer
from textual.widgets import Static

from yamb_env.cli.tui.app import Ishod, YambApp
from yamb_env.cli.tui.gledanje import Gledanje
from yamb_env.cli.tui.model import Upis
from yamb_env.errors import IllegalActionError


class WatchApp(YambApp):
    # Ove tipke dodaju se tipkama iz YambApp; ista tipka ovdje zamjenjuje onu iz YambApp.
    BINDINGS = [
        Binding("enter,space", "sljedeci", show=False),
        Binding("p", "pauza", show=False),
    ]

    def __init__(self, igra: Gledanje, delay: float | None) -> None:
        super().__init__(igra.seed, False)
        self.igra = igra
        self.gledanje = igra
        self.delay = delay
        self.pauza = False
        self.timer: Timer | None = None
        self.greska: str | None = None

    def on_mount(self) -> None:
        if self.delay is not None:
            self.timer = self.set_timer(self.delay, self.action_sljedeci)

    def osvjezi(self) -> None:
        """Kao u sučelju v2, uz podsjetnik za gledanje."""
        super().osvjezi()

        if self.delay is None:
            podsjetnik = "Enter/Space sljedeća odluka · ? pomoć · Q izlaz"
        else:
            podsjetnik = "Enter/Space sljedeća odluka · P pauza · ? pomoć · Q izlaz"
        self.query_one("#podsjetnik", Static).update(podsjetnik)

    def check_action(self, action: str, parameters: tuple[object, ...]) -> bool | None:
        """Tipke igre (1–5, R, N, :, T) ne rade ništa; ostalo kao u v2."""
        onemogucene = ("zadrzi", "baci", "najavi", "otvori_naredbu", "tutorial")
        if action in onemogucene:
            return False
        return super().check_action(action, parameters)

    def action_tutorial(self) -> None:
        pass

    def action_sljedeci(self) -> None:
        """Jedna odluka igrača (Enter, Space ili brojač uz delay)."""
        if self.timer is not None:
            self.timer.stop()

        if self.gledanje.gotovo:
            return

        prije = self.gledanje.kockice()
        polje = self.gledanje.kursor

        try:
            rezultat = self.gledanje.korak_bota()
        except IllegalActionError as e:
            self.greska = str(e)
            self.exit(Ishod(self.gledanje.seed, self.gledanje.ukupno(), "greska"))
            return

        self.obradi_s_animacijom(prije, polje, rezultat)

        if self.delay is not None:
            if not self.gledanje.gotovo and not self.pauza:
                self.timer = self.set_timer(self.delay, self.action_sljedeci)

    def action_pauza(self) -> None:
        if self.delay is None or self.gledanje.gotovo:
            return

        self.pauza = not self.pauza

        if self.pauza:
            if self.timer is not None:
                self.timer.stop()
            self.javi("Pauza.", dobro=True)
        else:
            self.timer = self.set_timer(self.delay, self.action_sljedeci)
            self.javi(None)

    def pokazi_kraj(self, prekinuto: bool) -> None:
        """Kraj partije bez ekrana rekorda: poruka u retku poruke."""
        ukupno = self.gledanje.ukupno()
        self.javi(f"Kraj partije! Konačni rezultat: {ukupno}. Q za izlaz.", dobro=True)

    def poruka_upisa(self, rezultat: Upis) -> None:
        if rezultat.kraj:
            return
        super().poruka_upisa(rezultat)

    def action_prekid(self) -> None:
        if self.timer is not None:
            self.timer.stop()

        if self.gledanje.gotovo:
            kako = "kraj"
        else:
            kako = "prekid"
        self.exit(Ishod(self.gledanje.seed, self.gledanje.ukupno(), kako))
