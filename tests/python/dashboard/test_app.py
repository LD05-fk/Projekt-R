"""E2E testovi okvira dashboarda i stranice „Pregled” nad pravom bazom (DASH-01-TEST)."""

import os
import shutil
import signal
import socket
import sqlite3
import subprocess
import sys
import time
import urllib.request
from collections.abc import Callable
from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest
from typer.testing import CliRunner

from yamb_env import stats
from yamb_env.cli import app
from yamb_env.errors import StoreError
from yamb_env.store import ResultStore

RunApp = Callable[..., AppTest]


@pytest.fixture
def kopija_baze(dashboard_db: Path, tmp_path: Path) -> Path:
    """Kopija testne baze za testove koji je mijenjaju."""
    kopija = tmp_path / "kopija.db"
    shutil.copy(dashboard_db, kopija)
    return kopija


def test_pregled_prikazuje_sve_evaluacije(dashboard_db: Path, run_app: RunApp) -> None:
    at = run_app(dashboard_db)

    assert not at.exception
    tablica = at.dataframe[0].value
    assert len(tablica) == 5
    assert tablica["Partija"].tolist() == [300] * 5

    redak = tablica[(tablica["Igrač"] == "test-agent") & (tablica["Generacija"] == 2)]
    with ResultStore(dashboard_db) as baza:
        ocekivano = stats.summary(baza, [2])["mean"][0]
    assert round(redak["Prosjek"].item(), 1) == round(ocekivano, 1)


def test_odabir_igraca_suzava_generacije_evaluacije_i_tablicu(
    dashboard_db: Path, run_app: RunApp
) -> None:
    at = run_app(dashboard_db)
    at.multiselect(key="sel_players").select("test-agent").run()

    assert not at.exception
    # AppTest opcije vraća kao tekst.
    assert at.multiselect(key="sel_generations").options == ["1", "2", "3"]
    assert len(at.multiselect(key="sel_run_ids").options) == 3
    tablica = at.dataframe[0].value
    assert tablica["Igrač"].tolist() == ["test-agent"] * 3


@pytest.mark.parametrize("stranica", ["views/distribution.py", "views/progress.py"])
def test_odabir_ostaje_nakon_druge_stranice(
    dashboard_db: Path, run_app: RunApp, stranica: str
) -> None:
    # „Distribucija” crta bočni odabir, a „Napredak” ne, pa bi ga Streamlit ondje obrisao.
    at = run_app(dashboard_db)
    at.multiselect(key="sel_run_ids").select(2).run()

    at.switch_page(stranica).run()
    assert not at.exception
    at.switch_page("views/runs.py").run()

    assert not at.exception
    assert at.session_state["sel_run_ids"] == [2]
    assert len(at.dataframe[0].value) == 1


@pytest.mark.parametrize(("postoji", "razlog"), [(False, "ne postoji"), (True, "je prazna")])
def test_poruka_upucuje_na_otvorenu_bazu(
    empty_db: Path, run_app: RunApp, postoji: bool, razlog: str
) -> None:
    if postoji:
        ResultStore(empty_db).close()

    at = run_app(empty_db)

    assert not at.exception
    poruka = at.info[0].value
    assert f"Baza `{empty_db}` {razlog}" in poruka
    # Razmak u putanji mora biti pod navodnicima da se naredba može kopirati.
    assert f"yamb eval random --db '{empty_db}'" in poruka
    assert empty_db.exists() == postoji


def test_novija_shema_prikazuje_gresku(kopija_baze: Path, run_app: RunApp) -> None:
    veza = sqlite3.connect(kopija_baze)
    veza.execute("PRAGMA user_version = 99")
    veza.close()
    with pytest.raises(StoreError) as greska:
        ResultStore(kopija_baze)

    at = run_app(kopija_baze)

    assert not at.exception
    assert [e.value for e in at.error] == [str(greska.value)]


def test_nova_evaluacija_vidljiva_je_nakon_osvjezavanja(kopija_baze: Path, run_app: RunApp) -> None:
    at = run_app(kopija_baze)
    assert len(at.dataframe[0].value) == 5

    argumenti = ["eval", "greedy", "--name", "novi", "--games", "50", "--db", str(kopija_baze)]
    rezultat = CliRunner().invoke(app, argumenti)
    assert rezultat.exit_code == 0, rezultat.output
    at.run()

    assert not at.exception
    tablica = at.dataframe[0].value
    assert len(tablica) == 6
    assert "novi" in tablica["Igrač"].tolist()


def test_nedopusten_port_vraca_kod_2() -> None:
    rezultat = CliRunner().invoke(app, ["dashboard", "--port", "70000"])
    assert rezultat.exit_code == 2


def slobodan_port() -> int:
    """Port koji je trenutačno slobodan, da test ne padne ako je 8765 zauzet."""
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def test_naredba_pokrece_server_a_ctrl_c_ga_gasi(dashboard_db: Path, tmp_path: Path) -> None:
    port = slobodan_port()
    naredba = [sys.executable, "-c", "from yamb_env.cli import app; app()", "dashboard"]
    naredba += ["--port", str(port), "--db", str(dashboard_db)]
    ispis = tmp_path / "ispis.txt"

    with ispis.open("w") as izlaz:
        # Vlastita grupa procesa: Ctrl+C u terminalu šalje SIGINT i naredbi i Streamlitu.
        proces = subprocess.Popen(
            naredba, stdout=izlaz, stderr=subprocess.STDOUT, start_new_session=True
        )
        try:
            status = cekaj_server(port, proces)
            assert status == 200, ispis.read_text()
            os.killpg(proces.pid, signal.SIGINT)
            assert proces.wait(timeout=15) == 0, ispis.read_text()
        finally:
            # Ako je test pao, ne ostavljaj server da radi u pozadini.
            try:
                os.killpg(proces.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            proces.wait()


def cekaj_server(port: int, proces: subprocess.Popen[bytes]) -> int | None:
    """Status adrese `/_stcore/health`; `None` ako server ne odgovori unutar 30 s."""
    kraj = time.monotonic() + 30
    while time.monotonic() < kraj and proces.poll() is None:
        try:
            with urllib.request.urlopen(
                f"http://localhost:{port}/_stcore/health", timeout=2
            ) as odgovor:
                return int(odgovor.status)
        except OSError:
            time.sleep(0.2)
    return None
