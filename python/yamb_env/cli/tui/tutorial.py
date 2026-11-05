"""Tutorial od tri ekrana (§Tutorial)."""

from rich.text import Text
from textual import events
from textual.app import ComposeResult
from textual.binding import Binding
from textual.screen import ModalScreen
from textual.widgets import Static

from yamb_env.cli.tui import boje
from yamb_env.cli.tui.kockice import velika_kockica

TIPKA = f"{boje.TINTA} on {boje.DOLJE}"


def tipka(naziv: str) -> tuple[str, str]:
    return (f" {naziv} ", TIPKA)


def stupac(naziv: str, indeks: int) -> tuple[str, str]:
    return (naziv, boje.BOJE_STUPACA[indeks])


TUTORIAL = [
    (
        "KOCKICE",
        Text.assemble(
            "Na početku svakog poteza kockice se bace same.\n",
            "Imaš još dva bacanja.\n\n",
            ("\n".join(velika_kockica(5)), boje.BODOVI),
            "\n\n",
            tipka("1–5"),
            " zadrži kockicu na toj poziciji (podigne se i požuti)\n",
            tipka("Space"),
            " ili ",
            tipka("R"),
            " baci one koje nisu zadržane\n",
            "Mišem: klik na kockicu, klik na ",
            tipka("BACI"),
        ),
    ),
    (
        "PLOČA",
        Text.assemble(
            "Strelicama ili mišem odaberi polje.\n",
            "Polje zasvijetli u boji stupca, a desno piše što to polje\n",
            "znači i koliko bodova donosi.\n\n",
            "Prazna dopuštena polja već pokazuju bodove, npr. ",
            ("+59", boje.BODOVI),
            ".\n",
            tipka("Enter"),
            " ili klik upisuje.\n\n",
            stupac("dolje", 0),
            " se puni odozgo, ",
            stupac("gore", 1),
            " odozdo, ",
            stupac("slobodna", 2),
            " bilo kojim redom,\n",
            "a u ",
            stupac("najavu", 3),
            " se upisuje samo najavljeno polje.",
        ),
    ),
    (
        "NAJAVA I POMOĆ",
        Text.assemble(
            "Odmah nakon 1. bacanja možeš najaviti redak: ",
            tipka("N"),
            ",\n",
            "ili ",
            tipka("Enter"),
            " na polju u stupcu ",
            stupac("najava", 3),
            ".\n",
            "Do kraja poteza tada smiješ upisati samo njega.\n\n",
            tipka("?"),
            " pomoć\n",
            tipka(":"),
            " redak za naredbe (",
            tipka("b 1 5"),
            ", ",
            tipka("u s tris"),
            ")\n",
            tipka("Q"),
            " prekid\n\n",
            "Tutorial se pokazuje samo pri prvom pokretanju.\n",
            "Ponovno: ",
            tipka("yamb play --tutorial"),
        ),
    ),
]


def stranica(i: int) -> Text:
    """Tekst i-tog ekrana (0–2) s naslovom i redom za navigaciju."""
    naslov, sadrzaj = TUTORIAL[i]
    tekst = Text()
    tekst.append(f"{i + 1}/3 · {naslov}\n\n", style=f"bold {boje.BODOVI}")
    tekst.append(sadrzaj)

    tocke = []
    for k in range(3):
        if k == i:
            tocke.append("●")
        else:
            tocke.append("○")
    navigacija = " ".join(tocke)

    if i == 2:
        akcija = "igraj!"
    else:
        akcija = "dalje"

    tekst.append(
        f"\n\n{navigacija}   ← natrag · →/Enter {akcija} · Esc preskoči",
        style=boje.PRIGUSENO,
    )
    return tekst


class TutorialScreen(ModalScreen[None]):
    BINDINGS = [
        Binding("right,enter,space", "dalje", show=False),
        Binding("left", "natrag", show=False),
        Binding("escape", "dismiss", show=False),
    ]

    def __init__(self) -> None:
        super().__init__()
        self.i = 0

    def compose(self) -> ComposeResult:
        yield Static(stranica(0), id="tutorial")

    def action_dalje(self) -> None:
        if self.i == 2:
            self.dismiss()
        else:
            self.i += 1
            self.query_one("#tutorial", Static).update(stranica(self.i))

    def action_natrag(self) -> None:
        if self.i > 0:
            self.i -= 1
        self.query_one("#tutorial", Static).update(stranica(self.i))

    def on_click(self, event: events.Click) -> None:
        self.action_dalje()
