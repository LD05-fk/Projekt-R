"""Unit testovi `yamb_env.evaluate` (EVAL-02-BE, korak 6).

Pokrivaju mjesta gdje greška tiho kvari usporedbu igrača: potez i bacanje upisa iz snimke
te vezu broja partije i seeda. Uz to i prekid: run ne smije ostati `running`.
E2E testovi naredbe `yamb eval` su u EVAL-02-TEST.
"""

from collections.abc import Iterator
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from yamb_env import evaluate as ev
from yamb_env.actions import announce, reroll, write
from yamb_env.errors import PlayerSpecError
from yamb_env.players import load_player
from yamb_env.seeding import game_seed
from yamb_env.store import ResultStore

DUMMY = str(Path(__file__).parent / "fixtures" / "dummy_player.py") + ":DummyPlayer"


@pytest.fixture
def store(tmp_path: Path) -> Iterator[ResultStore]:
    with ResultStore(tmp_path / "yamb.db") as s:
        yield s


def test_cell_turns_rolls() -> None:
    akcije = [
        write(0, 0),  # 1. potez: upis u 1. bacanju
        reroll(17),
        write(2, 4),  # 2. potez: upis u 2. bacanju
        announce(9),  # najava ne mijenja brojače
        reroll(3),
        reroll(1),
        write(3, 9),  # 3. potez: upis u 3. bacanju
    ]

    turns, rolls = ev.cell_turns_rolls(bytes(akcije))

    assert (turns[0, 0], rolls[0, 0]) == (0, 1)
    assert (turns[2, 4], rolls[2, 4]) == (1, 2)
    assert (turns[3, 9], rolls[3, 9]) == (2, 3)
    # Sva ostala polja nisu upisana.
    assert np.count_nonzero(turns == -1) == 53
    assert np.count_nonzero(rolls == -1) == 53


def test_broj_partije_odgovara_seedu(store: ResultStore, monkeypatch: pytest.MonkeyPatch) -> None:
    """3 mjesta, 7 partija: partije 7 i 8 se odigraju, ali ne spremaju."""
    monkeypatch.setattr(ev, "MAX_MJESTA", 3)

    run_id = ev.evaluate(load_player("greedy"), store=store, name="greedy", games=7, base_seed=5)

    partije = store.game_totals([run_id])
    ocekivani_seedovi = []
    for i in range(7):
        ocekivani_seedovi.append(game_seed(5, i))
    assert partije["game_index"].to_list() == list(range(7))
    assert partije["seed"].to_list() == ocekivani_seedovi
    assert store.runs()["status"].to_list() == ["finished"]


def test_prekid_sprema_odigrano_i_oznaci_failed(
    store: ResultStore, monkeypatch: pytest.MonkeyPatch
) -> None:
    pravi_batch = ev._batch

    def batch_pa_prekid(*argumenti: Any) -> None:
        pravi_batch(*argumenti)
        raise KeyboardInterrupt

    monkeypatch.setattr(ev, "_batch", batch_pa_prekid)

    with pytest.raises(KeyboardInterrupt):
        ev.evaluate(load_player("greedy"), store=store, name="greedy", games=5)

    run = store.runs().row(0, named=True)
    assert run["status"] == "failed"
    assert run["games_done"] == 5


def test_krivi_spec_ne_ostavlja_run(store: ResultStore) -> None:
    """Igrač bez `act_batch`: bez provjere bi Pool zauvijek pokretao nove procese."""
    with pytest.raises(PlayerSpecError):
        ev.evaluate(load_player(DUMMY), store=store, name="dummy", spec="nema.py:X", games=5)

    assert store.runs().height == 0
