"""Testovi `ResultStore` za turnire i partije više igrača (MP-03-BE1), nad pravom SQLite bazom."""

from collections.abc import Iterator
from pathlib import Path

import numpy as np
import pytest

from yamb_env import _core
from yamb_env.errors import StoreError
from yamb_env.replay import replay_match
from yamb_env.store import MatchRecord, ResultStore

Sjedalo = tuple[int, int, int, int]


@pytest.fixture
def store(tmp_path: Path) -> Iterator[ResultStore]:
    with ResultStore(tmp_path / "yamb.db") as s:
        yield s


@pytest.fixture
def sjedala(store: ResultStore) -> list[Sjedalo]:
    """Zapis partije za dvoje: `greedy` (id 1) pobijedi `dqn#2` (id 2)."""
    greedy = store.get_or_create_player("greedy", generation=None, kind="bot", spec="greedy")
    dqn = store.get_or_create_player("dqn", generation=2, kind="agent", spec="dqn.pt")
    return [(greedy, 2**64 - 1, 612, 1), (dqn, 7, 540, 2)]


def novi_turnir(store: ResultStore, seed_mode: str = "shared", format: str = "round-robin") -> int:
    return store.start_tournament(
        format=format, games_per_pairing=10, base_seed=2**64 - 1, label="t", seed_mode=seed_mode
    )


def test_turniri_i_broj_partija(store: ResultStore, sjedala: list[Sjedalo]) -> None:
    prvi = novi_turnir(store)
    drugi = novi_turnir(store, seed_mode="independent", format="knockout")
    store.add_matches([MatchRecord(i, sjedala) for i in range(3)], tournament_id=prvi)
    store.finish_tournament(prvi, "failed")

    turniri = store.tournaments()

    # Najnoviji je prvi, a turnir bez partija se također vidi.
    assert turniri["tournament_id"].to_list() == [drugi, prvi]
    assert turniri["matches"].to_list() == [0, 3]
    assert turniri["format"].to_list() == ["knockout", "round-robin"]
    assert turniri["seed_mode"].to_list() == ["independent", "shared"]
    assert turniri["status"].to_list() == ["running", "failed"]
    assert turniri["finished_at"].is_null().to_list() == [True, False]
    assert turniri["base_seed"].to_list() == [2**64 - 1] * 2


def test_neispravan_turnir(store: ResultStore) -> None:
    with pytest.raises(StoreError):
        novi_turnir(store, format="x")
    with pytest.raises(StoreError):
        novi_turnir(store, seed_mode="rotated")
    with pytest.raises(ValueError, match="status"):
        store.finish_tournament(novi_turnir(store), "running")


def test_rezultati_partije(store: ResultStore, sjedala: list[Sjedalo]) -> None:
    turnir = novi_turnir(store)
    # Turnir brojeve dobiva iz numpyja; bez pretvorbe bi SQLite spremio bajtove.
    zapis = MatchRecord(np.int64(5), sjedala, round=np.int64(2))  # type: ignore[arg-type]
    store.add_matches([zapis], tournament_id=turnir)

    zajednicko = {
        "match_id": 1,
        "match_index": 5,
        "round": 2,
        "tournament_id": turnir,
        "run_id": None,
    }
    greedy = {"seat": 0, "player_id": 1, "player": "greedy", "seed": 2**64 - 1}
    dqn = {"seat": 1, "player_id": 2, "player": "dqn#2", "seed": 7}
    assert store.match_results().to_dicts() == [
        {**zajednicko, **greedy, "total": 612, "rank": 1},
        {**zajednicko, **dqn, "total": 540, "rank": 2},
    ]


def test_filtri_rezultata(store: ResultStore, sjedala: list[Sjedalo]) -> None:
    turnir_a = novi_turnir(store)
    turnir_b = novi_turnir(store)
    run = store.start_run(
        1, kind="eval", base_seed=0, games_requested=1, sort_dice=True, num_players=3
    )
    # Broj sjedala razlikuje partije: 2 i 2 u turnirima, 3 u runu, 4 kod čovjeka.
    store.add_matches([MatchRecord(0, sjedala)], tournament_id=turnir_a)
    store.add_matches([MatchRecord(0, sjedala)], tournament_id=turnir_b)
    store.add_matches([MatchRecord(0, [*sjedala, sjedala[0]])], run_id=run)
    store.add_matches([MatchRecord(0, [*sjedala, *sjedala])])

    def partije(**filtar: int) -> list[int]:
        return store.match_results(**filtar)["match_id"].to_list()  # type: ignore[arg-type]

    assert partije() == [1, 1, 2, 2]  # u ljestvicu idu samo turnirske
    assert partije(tournament_id=turnir_b) == [2, 2]
    assert partije(run_id=run) == [3, 3, 3]
    assert partije(human=True) == [4, 4, 4, 4]
    assert partije(run_id=99) == []
    with pytest.raises(ValueError, match="najviše jedan filtar"):
        partije(run_id=run, human=True)

    brojevi = store._db.execute("SELECT num_players FROM matches ORDER BY id").fetchall()
    assert brojevi == [(2,), (2,), (3,), (4,)]


def test_10000_partija_je_jedna_transakcija(store: ResultStore, sjedala: list[Sjedalo]) -> None:
    serija = [MatchRecord(i, sjedala, actions=b"\x01") for i in range(10_000)]
    naredbe: list[str] = []
    store._db.set_trace_callback(naredbe.append)
    store.add_matches(serija, tournament_id=novi_turnir(store))
    store._db.set_trace_callback(None)

    assert naredbe.count("BEGIN") == 1
    assert naredbe.count("COMMIT") == 1
    assert store.match_results().height == 20_000


def test_greska_ponisti_cijelu_seriju(store: ResultStore, sjedala: list[Sjedalo]) -> None:
    turnir = novi_turnir(store)
    nepostojeci_igrac = MatchRecord(1, [sjedala[0], (99, 1, 100, 2)])
    with pytest.raises(StoreError):
        store.add_matches([MatchRecord(0, sjedala), nepostojeci_igrac], tournament_id=turnir)
    assert store.match_results().height == 0

    run = store.start_run(1, kind="eval", base_seed=0, games_requested=1, sort_dice=True)
    with pytest.raises(StoreError):
        store.add_matches([MatchRecord(0, sjedala)], tournament_id=turnir, run_id=run)

    # Nakon poništenja baza mora ostati upotrebljiva.
    store.add_matches([MatchRecord(0, sjedala)], tournament_id=turnir)
    assert store.match_results().height == 2


def test_ctrl_c_ponisti_seriju(store: ResultStore, sjedala: list[Sjedalo]) -> None:
    class Prekid:
        def __int__(self) -> int:
            raise KeyboardInterrupt

    zapis = MatchRecord(Prekid(), sjedala)  # type: ignore[arg-type]
    with pytest.raises(KeyboardInterrupt):
        store.add_matches([MatchRecord(0, sjedala), zapis])
    assert not store._db.in_transaction
    assert store.match_results(human=True).height == 0


def test_snimka_iz_baze_daje_istu_partiju(store: ResultStore, sjedala: list[Sjedalo]) -> None:
    seedovi = [2**64 - 1, 7, 2**63]
    partija = _core.MultiGame(3, seedovi, False)
    akcije = []
    while not partija.is_over():
        akcija = int(np.flatnonzero(partija.legal_mask())[-1])
        partija.step(akcija)
        akcije.append(akcija)
    rezultati = partija.totals()
    zapis = [(1, seed, rezultati[i], 1) for i, seed in enumerate(seedovi)]
    store.add_matches([MatchRecord(0, zapis, actions=bytes(akcije), sort_dice=False)])

    snimka = store.match_replay(1)

    assert snimka.seeds == seedovi
    assert snimka.sort_dice is False
    okviri = replay_match(snimka.seeds, snimka.actions, snimka.sort_dice)
    assert okviri[-1].totals.tolist() == rezultati[:3].tolist()


def test_partija_bez_snimke(store: ResultStore, sjedala: list[Sjedalo]) -> None:
    store.add_matches([MatchRecord(0, sjedala)])
    with pytest.raises(StoreError, match="Partija 1 nema snimku"):
        store.match_replay(1)
    with pytest.raises(StoreError, match="Partija 2 ne postoji"):
        store.match_replay(2)
