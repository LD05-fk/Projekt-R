"""Unit testovi `ResultStore` (EVAL-01-BE, korak 7).

Pokrivaju mjesta gdje greška tiho kvari podatke: pretvorbu seeda, duplikat igrača bez
generacije, rollback cijele serije i brojače izračunate iz ploče, te da je serija od 500
partija točno jedna transakcija. Integracijski testovi su u EVAL-01-TEST.
"""

from collections.abc import Iterator
from pathlib import Path

import numpy as np
import pytest

from yamb_env import _core
from yamb_env.errors import StoreError
from yamb_env.store import GameRecord, ResultStore
from yamb_env.store.store import i64_u_u64, u64_u_i64


@pytest.fixture
def store(tmp_path: Path) -> Iterator[ResultStore]:
    with ResultStore(tmp_path / "yamb.db") as s:
        yield s


def novi_run(store: ResultStore) -> int:
    igrac = store.get_or_create_player("greedy", generation=None, kind="bot", spec="greedy")
    return store.start_run(igrac, kind="eval", base_seed=0, games_requested=None, sort_dice=True)


@pytest.mark.parametrize(
    ("u64", "i64"),
    [(0, 0), (2**63 - 1, 2**63 - 1), (2**63, -(2**63)), (2**64 - 1, -1)],
)
def test_pretvorba_seeda(u64: int, i64: int) -> None:
    assert u64_u_i64(u64) == i64
    assert i64_u_u64(i64) == u64


def test_igrac_bez_generacije_nema_duplikat(store: ResultStore) -> None:
    prvi = store.get_or_create_player("greedy", generation=None, kind="bot", spec="greedy")
    drugi = store.get_or_create_player("greedy", generation=None, kind="bot", spec="greedy")

    assert prvi == drugi
    assert store.players().height == 1


def test_duplikat_game_index_ponisti_cijelu_seriju(store: ResultStore) -> None:
    run = novi_run(store)
    store.add_games(run, [GameRecord(game_index=0, seed=1, total=100)])

    # Partija 1 je ispravna, ali 0 već postoji: ni 1 ne smije ostati u bazi.
    serija = [
        GameRecord(game_index=1, seed=2, total=200),
        GameRecord(game_index=0, seed=3, total=300),
    ]
    with pytest.raises(StoreError):
        store.add_games(run, serija)

    assert store.game_totals([run])["game_index"].to_list() == [0]


def test_brojaci_iz_ploce(store: ResultStore) -> None:
    run = novi_run(store)
    cells = np.zeros((4, 14), dtype=np.int16)
    cells[0, 0:6] = 12  # gornji dio stupca dolje: 72 ≥ 60, jedini stupac s bonusom
    cells[3, 0:3] = 5  # tri uspjele najave
    store.add_games(run, [GameRecord(game_index=0, seed=1, total=87, cells=cells)])

    partija = store.game_totals([run]).row(0, named=True)
    assert partija["upper_bonus_count"] == 1
    assert partija["zero_count"] == 56 - 6 - 3
    assert partija["announce_success"] == 3


def test_500_partija_je_jedna_transakcija(store: ResultStore) -> None:
    run = novi_run(store)
    cells = np.ones((4, 14), dtype=np.int16)
    serija = [
        GameRecord(game_index=i, seed=i, total=56, cells=cells, actions=b"\x00" * 150)
        for i in range(500)
    ]

    naredbe: list[str] = []
    store._db.set_trace_callback(naredbe.append)
    store.add_games(run, serija)
    store._db.set_trace_callback(None)

    assert naredbe.count("BEGIN") == 1
    assert naredbe.count("COMMIT") == 1
    assert store.game_cells(run).height == 500 * 56


class PrekidPriPretvorbi:
    """Broj čiji `int()` glumi Ctrl+C usred `add_games`."""

    def __int__(self) -> int:
        raise KeyboardInterrupt


def test_ctrl_c_u_add_games_ponisti_transakciju(store: ResultStore) -> None:
    run = novi_run(store)
    zapis = GameRecord(game_index=0, seed=1, total=PrekidPriPretvorbi())  # type: ignore[arg-type]

    # Ctrl+C mora izaći kao KeyboardInterrupt, a ne kao StoreError.
    with pytest.raises(KeyboardInterrupt):
        store.add_games(run, [zapis])

    # Bez ROLLBACK-a bi finish_run ostao u nezatvorenoj transakciji i izgubio se.
    assert not store._db.in_transaction
    store.finish_run(run, "failed")
    assert store.runs()["status"].to_list() == ["failed"]


def test_runs_vraca_rules_version(store: ResultStore) -> None:
    novi_run(store)

    # stats.compare (EVAL-04) po njemu odlučuje smiju li se runovi upariti.
    assert store.runs()["rules_version"].to_list() == [_core.RULES_VERSION]
