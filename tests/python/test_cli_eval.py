"""E2E testovi naredbe `yamb eval` (EVAL-02-TEST): od argumenata do baze.

Najvažnije su dvije tvrdnje: partija `i` uvijek ima isti seed, i oba puta izvođenja
(`YambVecEnv` i procesi) daju istu partiju. Bez njih usporedba igrača ne vrijedi.
"""

import os
import signal
import sqlite3
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import polars as pl
import pytest
from typer.testing import CliRunner

from yamb_env.cli import app
from yamb_env.env import YambEnv
from yamb_env.evaluate import evaluate
from yamb_env.players import load_player
from yamb_env.seeding import game_seed
from yamb_env.store import ResultStore

RUNNER = CliRunner(env={"NO_COLOR": "1", "COLUMNS": "120"})

IGRACI = str(Path(__file__).parent / "players" / "first_legal.py")
FIRST_LEGAL = IGRACI + ":FirstLegal"
FIRST_LEGAL_BATCH = IGRACI + ":FirstLegalBatch"


@pytest.fixture
def db(tmp_path: Path) -> Path:
    return tmp_path / "yamb.db"


def yamb_eval(db: Path, *argumenti: str) -> Any:
    return RUNNER.invoke(app, ["eval", *argumenti, "--db", str(db)])


def uspjesno(db: Path, *argumenti: str) -> Any:
    rez = yamb_eval(db, *argumenti)
    assert rez.exit_code == 0, rez.output
    return rez


def najnoviji_run(db: Path) -> dict[str, Any]:
    with ResultStore(db) as store:
        return store.runs().row(0, named=True)


def partije(db: Path) -> pl.DataFrame:
    """Ishodi partija najnovijeg runa, bez stupaca koji ovise o bazi i vremenu."""
    run_id = najnoviji_run(db)["run_id"]
    with ResultStore(db) as store:
        sve = store.game_totals([run_id])
    return sve.select(
        "game_index", "seed", "total", "upper_bonus_count", "zero_count", "announce_success"
    )


def sql(db: Path, upit: str) -> list[Any]:
    veza = sqlite3.connect(db)
    try:
        return veza.execute(upit).fetchall()
    finally:
        veza.close()


def broj(x: float) -> str:
    return f"{x:.1f}".replace(".", ",")


def test_greedy_sprema_run_i_ispise_sazetak(db: Path) -> None:
    rez = uspjesno(db, "greedy", "--games", "1000")

    assert sql(db, "SELECT COUNT(*) FROM runs") == [(1,)]
    run = najnoviji_run(db)
    assert run["kind"] == "eval"
    assert run["status"] == "finished"
    assert run["games_requested"] == 1000
    assert run["rules_version"] == "hr-5d-v1"

    ocekivani_seedovi = []
    for i in range(1000):
        ocekivani_seedovi.append(game_seed(20261019, i))
    odigrane = partije(db)
    assert odigrane["game_index"].to_list() == list(range(1000))
    assert odigrane["seed"].to_list() == ocekivani_seedovi
    assert sql(db, "SELECT COUNT(*) FROM game_cells") == [(56_000,)]
    assert sql(db, "SELECT COUNT(*) FROM game_replays") == [(1000,)]

    # Ispisani brojevi odgovaraju bodovima u bazi.
    bodovi = odigrane["total"].to_numpy()
    for podatak in ("partija", "std", "medijan", "p10", "p90", "trajanje", "partija/s"):
        assert podatak in rez.stdout
    assert f"{broj(bodovi.mean())} ± " in rez.stdout
    redak_medijana = ""
    for redak in rez.stdout.splitlines():
        if "medijan" in redak:
            redak_medijana = redak
    assert broj(float(pl.Series(bodovi).median())) in redak_medijana


def test_isti_seed_daje_iste_partije_i_izravnim_pozivom(tmp_path: Path) -> None:
    prva, druga, izravna = tmp_path / "1.db", tmp_path / "2.db", tmp_path / "3.db"
    uspjesno(prva, "greedy", "--games", "500", "--seed", "7")
    uspjesno(druga, "greedy", "--games", "500", "--seed", "7")
    with ResultStore(izravna) as store:
        evaluate(load_player("greedy"), store=store, name="greedy", games=500, base_seed=7)

    assert partije(prva).equals(partije(druga))
    assert partije(prva).equals(partije(izravna))


def test_oba_puta_izvodenja_daju_iste_partije(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Procesi (1 i 4) i `YambVecEnv`; 300 partija su dva paketa, pa rade barem dva procesa."""
    zajednicko = ("--games", "300", "--seed", "3")
    jedan, cetiri, batch = tmp_path / "1.db", tmp_path / "4.db", tmp_path / "b.db"
    uspjesno(jedan, FIRST_LEGAL, "--workers", "1", *zajednicko)
    uspjesno(cetiri, FIRST_LEGAL, "--workers", "4", *zajednicko)
    # Sa 64 mjesta svako odigra više partija zaredom, pa se provjerava i prijelaz na novu.
    monkeypatch.setattr("yamb_env.evaluate.MAX_MJESTA", 64)
    uspjesno(batch, FIRST_LEGAL_BATCH, *zajednicko)

    assert partije(jedan).height == 300
    assert partije(jedan).equals(partije(cetiri))
    assert partije(jedan).equals(partije(batch))

    snimke = (
        "SELECT g.game_index, r.actions FROM games g"
        " JOIN game_replays r ON r.game_id = g.id ORDER BY g.game_index"
    )
    assert sql(jedan, snimke) == sql(batch, snimke)


@pytest.mark.parametrize("spec", [FIRST_LEGAL, FIRST_LEGAL_BATCH])
def test_igrac_dobiva_trazeni_oblik_opazanja(db: Path, spec: str) -> None:
    """Oblik pri svakom potezu provjerava sam igrač (`first_legal.py`)."""
    uspjesno(db, spec, "--games", "50", "--workers", "2", "--player-arg", "obs_mode=flat")
    assert najnoviji_run(db)["games_done"] == 50


def test_pise_u_serijama(db: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    velicine = []
    pravi_add_games = ResultStore.add_games

    def add_games(self: ResultStore, run_id: int, games: Any) -> None:
        velicine.append(len(games))
        pravi_add_games(self, run_id, games)

    monkeypatch.setattr(ResultStore, "add_games", add_games)
    uspjesno(db, "greedy", "--games", "5000")

    assert sum(velicine) == 5000
    assert min(velicine[:-1]) >= 500


def test_no_replays_ne_sprema_snimke(db: Path) -> None:
    uspjesno(db, "greedy", "--games", "20", "--no-replays")

    assert sql(db, "SELECT COUNT(*) FROM game_replays") == [(0,)]
    polja = sql(db, "SELECT COUNT(*), COUNT(turn), COUNT(roll) FROM game_cells GROUP BY game_id")
    assert polja == [(56, 56, 56)] * 20


def test_ime_generacija_i_oznaka(db: Path) -> None:
    uspjesno(
        db, "greedy", "--games", "5", "--name", "fake", "--generation", "3", "--label", "probni"
    )

    run = najnoviji_run(db)
    assert (run["player_name"], run["generation"], run["label"]) == ("fake", 3, "probni")


@pytest.mark.parametrize(
    ("argumenti", "kind", "spec"),
    [
        (["greedy"], "bot", "greedy"),
        (["greedy", "--kind", "agent", "--name", "x"], "agent", "greedy"),
        (["random", "--player-arg", "seed=5"], "bot", 'random {"seed": 5}'),
        (
            # JSON vrijednosti se pretvaraju, ostalo ostaje tekst (D47); ključevi idu abecedno.
            [
                FIRST_LEGAL_BATCH,
                "--player-arg",
                "x=abc",
                "--player-arg",
                'ime="007"',
                "--player-arg",
                "a=1",
            ],
            "agent",
            FIRST_LEGAL_BATCH + ' {"a": 1, "ime": "007", "x": "abc"}',
        ),
    ],
)
def test_kind_i_spec(db: Path, argumenti: list[str], kind: str, spec: str) -> None:
    uspjesno(db, *argumenti, "--games", "5")
    assert sql(db, "SELECT kind, spec FROM players") == [(kind, spec)]


def test_unsorted(tmp_path: Path) -> None:
    sortirana, nesortirana = tmp_path / "s.db", tmp_path / "n.db"
    uspjesno(sortirana, "random", "--games", "200", "--seed", "3")
    uspjesno(nesortirana, "random", "--games", "200", "--seed", "3", "--unsorted")

    assert najnoviji_run(nesortirana)["sort_dice"] is False
    assert sql(nesortirana, "SELECT DISTINCT sort_dice FROM game_replays") == [(0,)]
    assert partije(sortirana)["seed"].equals(partije(nesortirana)["seed"])

    # Snimka ponovno odigrana bez sortiranja daje iste bodove.
    snimke = sql(
        nesortirana,
        "SELECT g.game_index, g.total, r.actions FROM games g"
        " JOIN game_replays r ON r.game_id = g.id WHERE g.game_index < 20",
    )
    assert len(snimke) == 20
    env = YambEnv(sort_dice=False)
    for i, bodovi, akcije in snimke:
        env.reset(seed=game_seed(3, i))
        for akcija in akcije:
            _, _, gotovo, _, info = env.step(akcija)
        assert gotovo
        assert info["total"] == bodovi


def test_nepoznat_igrac_ne_ostavlja_run(db: Path) -> None:
    rez = yamb_eval(db, "nepostoji")

    assert rez.exit_code == 1
    assert "neispravan igrač 'nepostoji'" in rez.output
    assert "Traceback" not in rez.output
    with ResultStore(db) as store:
        assert store.runs().height == 0


@pytest.mark.parametrize(
    "argumenti",
    [["--games", "0"], ["--player-arg", "bez_jednako"], ["--player-arg", "generation=3"]],
)
def test_neispravni_argumenti(db: Path, argumenti: list[str]) -> None:
    rez = yamb_eval(db, "greedy", *argumenti)

    assert rez.exit_code == 2, rez.output
    assert not db.exists()


def test_ctrl_c_sprema_odigrano(db: Path) -> None:
    naredba = [sys.executable, "-c", "from yamb_env.cli import app; app()"]
    proces = subprocess.Popen(
        [*naredba, "eval", "greedy", "--games", "200000", "--db", str(db)],
        stderr=subprocess.PIPE,
        text=True,
        env={**os.environ, "COLUMNS": "120"},
    )
    try:
        # Čekaj prvu zapisanu seriju, a ne zadano vrijeme: CI je sporiji od laptopa.
        rok = time.monotonic() + 60
        while not _ima_partija(db):
            assert proces.poll() is None, "yamb eval je završio prije prekida"
            assert time.monotonic() < rok, "nijedna serija nije zapisana"
            time.sleep(0.05)
        proces.send_signal(signal.SIGINT)
        _, greske = proces.communicate(timeout=60)
    finally:
        proces.kill()

    assert proces.returncode == 1, greske
    assert "Traceback" not in greske
    run = najnoviji_run(db)
    assert run["status"] == "failed"
    assert 0 < run["games_done"] < 200_000
    poruka = f"run {run['run_id']} označen kao failed, spremljeno {run['games_done']} partija."
    assert poruka in greske
    # Svaka spremljena partija je cijela.
    nepotpune = "SELECT game_id FROM game_cells GROUP BY game_id HAVING COUNT(*) != 56"
    assert sql(db, nepotpune) == []
    assert sql(db, "SELECT COUNT(*) FROM game_cells") == [(56 * run["games_done"],)]


def _ima_partija(db: Path) -> bool:
    if not db.exists():
        return False
    try:
        return sql(db, "SELECT COUNT(*) FROM games") != [(0,)]
    except sqlite3.OperationalError:  # migracija još nije napravila tablice
        return False
