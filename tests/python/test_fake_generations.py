"""Integracijski testovi lažnih generacija (BOT-04-TEST): naredba, baza i bot `noisy`.

Najvažnija tvrdnja: prosjek raste s generacijom, pa krivulja napretka izgleda kao učenje.
Neispravne specove i `--base heuristic` bez registriranog bota provjerava `test_noisy_unit.py`.
"""

import shutil
import sqlite3
from pathlib import Path
from typing import Any

import polars as pl
import pytest
from scipy.stats import spearmanr
from typer.testing import CliRunner

from tests.python.cli_helpers import odigraj_bota
from yamb_env import players
from yamb_env.cli import app
from yamb_env.env import YambEnv
from yamb_env.players import load_player
from yamb_env.players.builtin import GreedyPlayer
from yamb_env.players.noisy import NoisyPlayer
from yamb_env.seeding import game_seed
from yamb_env.store import ResultStore

RUNNER = CliRunner(env={"NO_COLOR": "1", "COLUMNS": "120"})
PARTIJA = 2000


class BiljeziPozive(GreedyPlayer):
    """`greedy` koji broji pozive `act` i `act_batch`."""

    def __init__(self) -> None:
        super().__init__()
        self.pozivi = 0

    def act(self, obs: dict[str, Any], action_mask: Any) -> int:
        self.pozivi += 1
        return super().act(obs, action_mask)

    def act_batch(self, obs: dict[str, Any], action_masks: Any) -> Any:
        self.pozivi += 1
        return super().act_batch(obs, action_masks)


def fake_generations(db: Path, *argumenti: str) -> Any:
    return RUNNER.invoke(app, ["fake-generations", *argumenti, "--db", str(db)])


def uspjesno(db: Path, *argumenti: str) -> None:
    rez = fake_generations(db, *argumenti)
    assert rez.exit_code == 0, rez.output


def procitaj(db: Path) -> tuple[pl.DataFrame, pl.DataFrame]:
    """Igrači po generaciji i runovi po redu nastanka."""
    with ResultStore(db) as store:
        return store.players().sort("generation"), store.runs().sort("run_id")


def sadrzaj(db: Path) -> list[str]:
    """Cijela baza kao popis SQL naredbi."""
    veza = sqlite3.connect(db)
    try:
        return list(veza.iterdump())
    finally:
        veza.close()


@pytest.fixture(scope="module")
def deset_generacija(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """Baza s 10 generacija po 2000 partija; testovi je ne mijenjaju."""
    db = tmp_path_factory.mktemp("generacije") / "yamb.db"
    uspjesno(db, "--base", "greedy", "--games", str(PARTIJA))
    return db


# Naredba i baza


def test_deset_generacija_u_bazi(deset_generacija: Path) -> None:
    igraci, runovi = procitaj(deset_generacija)

    assert igraci["name"].to_list() == ["fake-agent"] * 10
    assert igraci["kind"].to_list() == ["agent"] * 10
    assert igraci["generation"].to_list() == list(range(1, 11))
    skillovi = ("0.1", "0.2", "0.3", "0.4", "0.5", "0.6", "0.7", "0.8", "0.9", "1.0")
    assert igraci["spec"].to_list() == [f"noisy:greedy?skill={s}" for s in skillovi]

    assert runovi["generation"].to_list() == list(range(1, 11))
    assert runovi["kind"].to_list() == ["eval"] * 10
    assert runovi["status"].to_list() == ["finished"] * 10
    assert runovi["base_seed"].to_list() == [20261019] * 10
    assert runovi["games_done"].to_list() == [PARTIJA] * 10


def test_prosjek_raste_s_generacijom(deset_generacija: Path) -> None:
    _, runovi = procitaj(deset_generacija)
    generacije = runovi["generation"].to_list()
    prosjeci = []
    with ResultStore(deset_generacija) as store:
        for run_id in runovi["run_id"]:
            prosjeci.append(float(store.game_totals([run_id])["total"].to_numpy().mean()))

    rho = float(spearmanr(generacije, prosjeci).statistic)

    redci = [f"generacija {g}: {p:.2f}" for g, p in zip(generacije, prosjeci, strict=True)]
    opis = "\n".join([*redci, f"Spearmanov rho = {rho:.4f}"])
    print(opis)  # vidi se uz `pytest -s`; brojke idu u dokumentaciju
    assert rho >= 0.9, opis


def test_generacije_dijele_seedove(tmp_path: Path) -> None:
    db = tmp_path / "yamb.db"
    uspjesno(db, "--base", "greedy", "--generations", "1-2", "--games", "100", "--seed", "7")

    _, runovi = procitaj(db)
    assert runovi["base_seed"].to_list() == [7, 7]
    ocekivano = [game_seed(7, i) for i in range(100)]
    with ResultStore(db) as store:
        for run_id in runovi["run_id"]:
            assert store.game_totals([run_id]).sort("game_index")["seed"].to_list() == ocekivano


def test_ponovno_pokretanje_ne_duplicira_igrace(deset_generacija: Path, tmp_path: Path) -> None:
    kopija = Path(shutil.copy(deset_generacija, tmp_path / "yamb.db"))

    uspjesno(kopija, "--base", "greedy", "--generations", "3-4", "--games", "100")

    igraci, runovi = procitaj(kopija)
    assert len(igraci) == 10
    assert len(runovi) == 12
    assert runovi["generation"].to_list()[-2:] == [3, 4]


@pytest.mark.parametrize("osnova", ["greedy", "heuristic"])
def test_zadana_osnova(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, osnova: str) -> None:
    monkeypatch.delitem(players._UGRADENI, "heuristic", raising=False)
    if osnova == "heuristic":
        monkeypatch.setitem(players._UGRADENI, "heuristic", GreedyPlayer)
    db = tmp_path / "yamb.db"

    uspjesno(db, "--generations", "1-2", "--games", "10")

    igraci, _ = procitaj(db)
    assert igraci["spec"].to_list() == [f"noisy:{osnova}?skill=0.1", f"noisy:{osnova}?skill=0.2"]


@pytest.mark.parametrize("raspon", ["0-3", "5-2", "abc"])
def test_neispravan_raspon_ne_mijenja_punu_bazu(tmp_path: Path, raspon: str) -> None:
    db = tmp_path / "yamb.db"
    uspjesno(db, "--base", "greedy", "--generations", "1", "--games", "10")
    prije = sadrzaj(db)

    rez = fake_generations(db, "--generations", raspon)

    assert rez.exit_code == 1
    assert sadrzaj(db) == prije


# Bot `noisy` kroz `act` (put `act_batch` pokriva test_noisy_unit.py)


def test_skill_1_igra_kao_greedy() -> None:
    igrac = load_player("noisy:greedy?skill=1.0")
    greedy = load_player("greedy")
    env = YambEnv()
    partija = 0
    obs, info = env.reset(seed=game_seed(20261019, partija))

    for korak in range(10_000):
        maska = info["action_mask"]
        akcija = igrac.act(obs, maska)
        assert akcija == greedy.act(obs, maska), f"partija {partija}, korak {korak}"
        obs, _, gotovo, _, info = env.step(akcija)
        if gotovo:
            partija += 1
            obs, info = env.reset(seed=game_seed(20261019, partija))


def test_skill_0_nikad_ne_zove_osnovu() -> None:
    osnova = BiljeziPozive()
    igrac = NoisyPlayer(osnova, 0.0)
    env = YambEnv()

    for i in range(100):
        igrac.reset()
        obs, info = env.reset(seed=game_seed(20261019, i))
        gotovo = False
        while not gotovo:
            obs, _, gotovo, _, info = env.step(igrac.act(obs, info["action_mask"]))

    assert osnova.pozivi == 0


def test_seed_bota_odreduje_partiju() -> None:
    prva, _ = odigraj_bota("noisy:greedy?skill=0.5&seed=3", 42)
    druga, _ = odigraj_bota("noisy:greedy?skill=0.5&seed=3", 42)
    drugi_seed, _ = odigraj_bota("noisy:greedy?skill=0.5&seed=4", 42)

    assert prva == druga
    assert prva != drugi_seed


def test_izravno_napravljen_igra_kao_iz_speca(monkeypatch: pytest.MonkeyPatch) -> None:
    iz_speca, _ = odigraj_bota("noisy:greedy?skill=0.5", 42)

    # Isti helper, ali igrač nastaje izravno, bez parsiranja speca i bez zadanog seeda.
    monkeypatch.setitem(
        players._UGRADENI, "izravno", lambda: NoisyPlayer(load_player("greedy"), 0.5)
    )
    izravno, _ = odigraj_bota("izravno", 42)

    assert izravno == iz_speca
