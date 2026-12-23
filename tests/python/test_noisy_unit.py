"""Unit testovi bota `noisy` i naredbe `yamb fake-generations` (BOT-04-BE).

Rast prosjeka s generacijom i svih 10 evaluacija provjerava BOT-04-TEST.
"""

import importlib.util
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from typer.testing import CliRunner

from yamb_env import players
from yamb_env.cli import app
from yamb_env.errors import PlayerSpecError
from yamb_env.players import load_player, noisy
from yamb_env.players.builtin import GreedyPlayer
from yamb_env.store import ResultStore
from yamb_env.vec_env import YambVecEnv

RUNNER = CliRunner(env={"NO_COLOR": "1", "COLUMNS": "120"})


class BrojiPozive(GreedyPlayer):
    """`greedy` koji broji pozive `act_batch`."""

    def __init__(self) -> None:
        super().__init__()
        self.pozivi = 0

    def act_batch(self, obs: dict[str, Any], action_masks: Any) -> Any:
        self.pozivi += 1
        return super().act_batch(obs, action_masks)


def test_spec_postavlja_osnovu_skill_i_seed() -> None:
    igrac = load_player("noisy:greedy?skill=0.7&seed=3", generation=7)

    assert isinstance(igrac, players.BatchPlayer)
    assert isinstance(igrac, noisy.NoisyPlayer)
    assert igrac.base.name == "greedy"
    assert igrac.skill == 0.7
    assert igrac.generation == 7
    # Seed 3 mora stići do bota: isti brojevi kao iz izravno napravljenog.
    izravno = noisy.NoisyPlayer(load_player("greedy"), 0.7, 3)
    assert igrac._rng.random() == izravno._rng.random()


@pytest.mark.parametrize(
    ("spec", "razlog"),
    [
        ("noisy:greedy", "nedostaje skill"),
        ("noisy:greedy?seed=1", "nedostaje skill"),
        ("noisy:greedy?0.7", "postavke moraju biti oblika"),
        ("noisy:greedy?skill=abc", "skill mora biti broj"),
        ("noisy:greedy?skill=1.5", "skill mora biti broj"),
        ("noisy:greedy?skill=nan", "skill mora biti broj"),
        ("noisy:greedy?skill=0.5&seed=x", "seed mora biti cijeli broj"),
        ("noisy:greedy?skill=0.5&seed=-1", "seed mora biti cijeli broj"),
        ("noisy:greedy?skill=0.5&foo=1", "nepoznat parametar"),
        ("noisy:greedy?skill=0.5&skill=0.6", "zadan je više puta"),
        ("noisy:random?skill=0.5", "osnova mora biti"),
    ],
)
def test_neispravan_spec(spec: str, razlog: str) -> None:
    with pytest.raises(PlayerSpecError, match=razlog):
        load_player(spec)


def test_noisy_ne_prima_player_arg() -> None:
    # Inače bi bio zanemaren, a svejedno zapisan u bazu kao da vrijedi.
    with pytest.raises(PlayerSpecError, match="ne prima dodatne argumente"):
        load_player("noisy:greedy?skill=0.5", seed=5)


@pytest.mark.parametrize("skill", [0.0, 0.5, 1.0])
def test_act_batch(skill: float) -> None:
    osnova = BrojiPozive()
    igrac = noisy.NoisyPlayer(osnova, skill)
    assert isinstance(igrac, noisy._NoisyBatch)
    greedy = GreedyPlayer()

    env = YambVecEnv(64)
    obs, info = env.reset(seed=5)
    for _ in range(100):
        maska = info["action_mask"]
        akcije = igrac.act_batch(obs, maska)
        assert maska[np.arange(64), akcije].all()
        if skill == 1.0:
            assert np.array_equal(akcije, greedy.act_batch(obs, maska))
        obs, _, _, _, info = env.step(akcije)
    env.close()

    if skill == 0.0:
        assert osnova.pozivi == 0


def test_noisy_ne_uvozi_heuristic(monkeypatch: pytest.MonkeyPatch) -> None:
    # None u sys.modules znači da bi svaki uvoz tog modula pao, kao da datoteke nema.
    monkeypatch.setitem(sys.modules, "yamb_env.players.heuristic", None)
    assert noisy.__file__ is not None
    opis = importlib.util.spec_from_file_location("noisy_bez_heuristic", noisy.__file__)
    assert opis is not None and opis.loader is not None
    modul = importlib.util.module_from_spec(opis)
    opis.loader.exec_module(modul)


def test_fake_generations_sprema_generacije(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delitem(players._UGRADENI, "heuristic", raising=False)
    db = tmp_path / "yamb.db"
    argumenti = ["--generations", "3-4", "--games", "20", "--seed", "7", "--db", str(db)]

    rez = RUNNER.invoke(app, ["fake-generations", *argumenti])

    assert rez.exit_code == 0, rez.output
    with ResultStore(db) as store:
        igraci = store.players()
        runovi = store.runs()
    assert igraci["name"].to_list() == ["fake-agent", "fake-agent"]
    assert igraci["kind"].to_list() == ["agent", "agent"]
    assert igraci["generation"].to_list() == [3, 4]
    assert igraci["spec"].to_list() == ["noisy:greedy?skill=0.3", "noisy:greedy?skill=0.4"]
    assert runovi["base_seed"].to_list() == [7, 7]
    assert runovi["games_done"].to_list() == [20, 20]


@pytest.mark.parametrize(
    ("argumenti", "poruka"),
    [
        (["--generations", "0-3"], "neispravan raspon"),
        (["--generations", "5-2"], "neispravan raspon"),
        (["--generations", "abc"], "neispravan raspon"),
        (["--base", "heuristic"], "heuristic još ne postoji"),
    ],
)
def test_fake_generations_greska_ne_dira_bazu(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, argumenti: list[str], poruka: str
) -> None:
    monkeypatch.delitem(players._UGRADENI, "heuristic", raising=False)
    db = tmp_path / "yamb.db"

    rez = RUNNER.invoke(app, ["fake-generations", *argumenti, "--db", str(db)])

    assert rez.exit_code == 1
    assert poruka in rez.stderr
    assert not db.exists()
