"""Zajednička testna baza i pokretanje dashboarda u testovima (DASH-01-TEST, za DASH-02..08)."""

import shutil
import sys
from collections.abc import Callable, Iterator
from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest
from typer.testing import CliRunner

import yamb_env
from yamb_env.cli import app

DASHBOARD = Path(yamb_env.__file__).parent / "dashboard" / "app.py"

# Redoslijed određuje run_id: prva evaluacija je run 1, zadnja run 5.
EVALUACIJE = [
    ["random", "--name", "test-agent", "--generation", "1", "--games", "300", "--seed", "5"],
    ["greedy", "--name", "test-agent", "--generation", "2", "--games", "300", "--seed", "5"],
    ["greedy", "--name", "test-agent", "--generation", "3", "--games", "300", "--seed", "6"],
    ["greedy", "--games", "300", "--seed", "5"],
    ["random", "--games", "300", "--seed", "5"],
]


@pytest.fixture(scope="session")
def dashboard_db(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """Baza s pet evaluacija po 300 partija, upisanih kroz `yamb eval` s fiksnim seedovima.

    Igrač `test-agent` ima generacije 1, 2 i 3, a botovi `greedy` i `random` nemaju generaciju.
    Bazu dijele svi testovi, pa se ne smije mijenjati: test koji u nju piše radi nad kopijom.
    """
    baza = tmp_path_factory.mktemp("dashboard") / "yamb.db"
    for argumenti in EVALUACIJE:
        rezultat = CliRunner().invoke(app, ["eval", *argumenti, "--db", str(baza)])
        assert rezultat.exit_code == 0, rezultat.output
    return baza


@pytest.fixture
def kopija_baze(dashboard_db: Path, tmp_path: Path) -> Path:
    """Kopija testne baze za testove koji je mijenjaju."""
    kopija = tmp_path / "kopija.db"
    shutil.copy(dashboard_db, kopija)
    return kopija


@pytest.fixture
def empty_db(tmp_path: Path) -> Path:
    """Putanja baze koja ne postoji; razmak u imenu provjerava navodnike u ispisanoj naredbi."""
    return tmp_path / "moja baza.db"


@pytest.fixture
def run_app(monkeypatch: pytest.MonkeyPatch) -> Iterator[Callable[..., AppTest]]:
    """Funkcija `run_app(db, page=None)`: otvori dashboard nad bazom `db` i vrati `AppTest`.

    `page` je putanja stranice, npr. `"views/distribution.py"`; bez nje se otvara „Pregled”.
    Plotly graf čita se kao `json.loads(at.get("plotly_chart")[i].proto.spec)`.
    Kad test padne, pytest uz grešku ispiše iznimke i sadržaj stranice.
    """
    # AppTest skriptu dashboarda postavi kao `__main__` i ne vrati staro stanje. Bez ovoga bi je
    # kasniji testovi s više procesa izvodili u svakom radniku, a Pool bi zauvijek visio.
    # monkeypatch na kraju testa vraća zatečenu vrijednost.
    monkeypatch.setitem(sys.modules, "__main__", sys.modules["__main__"])
    otvorene = []

    def pokreni(db: Path, page: str | None = None) -> AppTest:
        monkeypatch.setenv("YAMB_DB", str(db))
        at = AppTest.from_file(DASHBOARD, default_timeout=60)
        otvorene.append(at)
        at.run()
        if page is not None:
            at.switch_page(page).run()
        return at

    yield pokreni

    # Pytest ovaj ispis prikazuje samo za test koji je pao.
    for at in otvorene:
        print("Iznimke:", at.exception)
        print("Stranica:", at.main)
