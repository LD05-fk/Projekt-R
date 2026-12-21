"""Integracijski testovi `ResultStore` nad pravom SQLite datotekom (EVAL-01-TEST).

Bez mockova: svaka baza je u `tmp_path`. Pokrivaju otvaranje i migracije, PRAGMA postavke,
pisanje u serijama i čitanje natrag, NULL vrijednosti, kaskadno brisanje i filtre čitanja.
Ono što već provjerava `test_store_unit.py` (pretvorba seeda, duplikat igrača bez generacije,
rollback serije s duplim `game_index`, brojači iz ploče, 500 partija = jedna transakcija,
Ctrl+C u `add_games`) ovdje se ne ponavlja.
"""

import sqlite3
from collections.abc import Callable, Iterator
from pathlib import Path

import numpy as np
import pytest

from yamb_env.errors import StoreError
from yamb_env.store import GameRecord, ResultStore

MakeRecords = Callable[[int, int], list[GameRecord]]

TABLICE = ["players", "runs", "games", "game_cells", "game_replays"]

# Stupci `runs()` redom kako ih navodi api/store.md.
STUPCI_RUNS = [
    "run_id",
    "player_id",
    "player_name",
    "generation",
    "player_kind",
    "kind",
    "label",
    "status",
    "base_seed",
    "games_requested",
    "games_done",
    "sort_dice",
    "num_players",
    "rules_version",
    "started_at",
    "finished_at",
]


@pytest.fixture
def store(tmp_path: Path) -> Iterator[ResultStore]:
    with ResultStore(tmp_path / "yamb.db") as s:
        yield s


def novi_run(store: ResultStore, ime: str = "greedy", kind: str = "eval") -> int:
    igrac = store.get_or_create_player(ime, generation=None, kind="bot", spec=ime)
    return store.start_run(igrac, kind=kind, base_seed=0, games_requested=None, sort_dice=True)


def broj_redaka(store: ResultStore, tablica: str) -> int:
    # Ime tablice dolazi samo iz TABLICE, pa f-string ovdje nije SQL injection.
    return int(store._db.execute(f"SELECT COUNT(*) FROM {tablica}").fetchone()[0])


def pragma(store: ResultStore, ime: str) -> object:
    return store._db.execute(f"PRAGMA {ime}").fetchone()[0]


# --- otvaranje i migracije ---


def test_nova_baza_u_novoj_mapi(tmp_path: Path) -> None:
    putanja = tmp_path / "a" / "b.db"

    with ResultStore(putanja) as store:
        assert putanja.exists()
        assert pragma(store, "user_version") == 1
        assert pragma(store, "journal_mode") == "wal"
        assert pragma(store, "foreign_keys") == 1
        assert pragma(store, "busy_timeout") == 5000


def test_ponovno_otvaranje_cuva_podatke(tmp_path: Path, make_records: MakeRecords) -> None:
    putanja = tmp_path / "yamb.db"
    with ResultStore(putanja) as store:
        store.add_games(novi_run(store), make_records(3, 1))
        prije = {t: broj_redaka(store, t) for t in TABLICE}

    # Migracija se ne smije ponoviti (CREATE TABLE bi pao) niti dirati podatke.
    with ResultStore(putanja) as store:
        poslije = {t: broj_redaka(store, t) for t in TABLICE}

    assert poslije == prije
    assert prije["game_cells"] == 3 * 56


def test_baza_novija_od_koda(tmp_path: Path) -> None:
    putanja = tmp_path / "yamb.db"
    veza = sqlite3.connect(putanja)
    veza.execute("PRAGMA user_version = 99")
    veza.close()

    with pytest.raises(StoreError) as greska:
        ResultStore(putanja)

    assert greska.value.code == "STORE_ERROR"
    assert "99" in str(greska.value)


def test_putanja_iz_yamb_db(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    putanja = tmp_path / "env.db"
    monkeypatch.setenv("YAMB_DB", str(putanja))

    ResultStore().close()

    assert putanja.exists()


# --- pisanje i čitanje ---


def test_1000_partija_u_dvije_serije(store: ResultStore, make_records: MakeRecords) -> None:
    run = novi_run(store)
    zapisi = make_records(1000, 7)

    store.add_games(run, zapisi[:500])
    store.add_games(run, zapisi[500:])

    # Seed i total se vraćaju točno, i seed ≥ 2**63 (zapis 0 ima 2**64 − 1).
    partije = store.game_totals([run])
    assert partije["game_index"].to_list() == list(range(1000))
    assert partije["total"].to_list() == [z.total for z in zapisi]
    assert partije["seed"].to_list() == [z.seed for z in zapisi]
    assert partije["seed"][0] == 2**64 - 1

    # Toplinska mapa: prosjek po polju jednak je numpyjevom nad istim pločama.
    ploce = np.stack([z.cells for z in zapisi if z.cells is not None])
    ocekivano = ploce.mean(axis=0)
    mapa = store.cell_stats(run)
    assert mapa.height == 56
    assert mapa["n"].to_list() == [1000] * 56
    for redak in mapa.iter_rows(named=True):
        assert redak["mean_score"] == pytest.approx(ocekivano[redak["col"], redak["row"]], abs=1e-9)

    assert store.game_cells(run).height == 1000 * 56
    assert broj_redaka(store, "game_replays") == 1000


def test_game_cells_vraca_polja_i_poteze(store: ResultStore, make_records: MakeRecords) -> None:
    run = novi_run(store)
    zapisi = make_records(10, 3)
    store.add_games(run, zapisi)

    polja = store.game_cells(run)

    assert polja.columns == ["game_id", "col", "row", "score", "turn", "roll"]
    assert polja.height == 560
    # Prva partija: polja po (col, row), isti redoslijed kao ravna ploča.
    prva = polja.filter(polja["game_id"] == polja["game_id"].min())
    assert zapisi[0].cells is not None and zapisi[0].turns is not None
    assert prva["score"].to_list() == zapisi[0].cells.ravel().tolist()
    assert prva["turn"].to_list() == zapisi[0].turns.ravel().tolist()


def test_nepotpuni_zapisi_daju_null(store: ResultStore, make_records: MakeRecords) -> None:
    run = novi_run(store)
    s_plocom = make_records(1, 5)[0]
    s_plocom.turns = None
    s_plocom.rolls = None
    s_plocom.actions = None
    bez_ploce = GameRecord(game_index=1, seed=2, total=250)

    store.add_games(run, [s_plocom, bez_ploce])

    # Partija bez snimke: polja su spremljena, ali turn/roll su NULL i nema retka snimke.
    polja = store.game_cells(run)
    assert polja.height == 56
    assert polja["turn"].null_count() == 56
    assert polja["roll"].null_count() == 56
    assert broj_redaka(store, "game_replays") == 0

    # Partija bez ploče: brojači ostaju NULL.
    druga = store.game_totals([run]).row(1, named=True)
    assert druga["upper_bonus_count"] is None
    assert druga["zero_count"] is None
    assert druga["announce_success"] is None


def test_add_games_za_nepostojeci_run(store: ResultStore) -> None:
    with pytest.raises(StoreError):
        store.add_games(999, [GameRecord(game_index=0, seed=1, total=1)])


def test_finish_run(store: ResultStore) -> None:
    run = novi_run(store)

    store.finish_run(run, "failed")

    redak = store.runs().row(0, named=True)
    assert redak["status"] == "failed"
    assert redak["finished_at"] is not None
    with pytest.raises(ValueError):
        store.finish_run(run, "x")


def test_brisanje_igraca_brise_sve_njegovo(store: ResultStore, make_records: MakeRecords) -> None:
    run = novi_run(store)
    store.add_games(run, make_records(5, 2))
    igrac = int(store.runs()["player_id"][0])

    store._db.execute("DELETE FROM players WHERE id = ?", (igrac,))

    for tablica in TABLICE:
        assert broj_redaka(store, tablica) == 0, tablica


def test_live_games_since(store: ResultStore) -> None:
    run = novi_run(store, kind="live")
    # Upis obrnutim redom: rezultat mora biti uzlazan po game_index, ne po redoslijedu upisa.
    zapisi = [GameRecord(game_index=i, seed=0, total=100 + i) for i in reversed(range(10))]
    store.add_games(run, zapisi)

    nove = store.live_games_since(run, 4)

    assert nove["game_index"].to_list() == [5, 6, 7, 8, 9]
    assert nove["total"].to_list() == [105, 106, 107, 108, 109]


def test_runs_filtri_i_stupci(store: ResultStore, make_records: MakeRecords) -> None:
    trazeni = novi_run(store, "greedy", "eval")
    store.add_games(trazeni, make_records(4, 1))
    novi_run(store, "greedy", "live")
    novi_run(store, "random", "eval")
    covjek = store.get_or_create_player("luka", generation=None, kind="human", spec="human")
    store.start_run(
        covjek, kind="human", base_seed=None, games_requested=None, sort_dice=True, num_players=2
    )

    samo_greedy_eval = store.runs(player_name="greedy", kind="eval")
    assert samo_greedy_eval.columns == STUPCI_RUNS
    assert samo_greedy_eval["run_id"].to_list() == [trazeni]
    assert samo_greedy_eval["games_done"].to_list() == [4]
    assert samo_greedy_eval["num_players"].to_list() == [1]

    ljudski = store.runs(kind="human")
    assert ljudski["player_name"].to_list() == ["luka"]
    assert ljudski["num_players"].to_list() == [2]
    assert store.runs().height == 4


# --- greške i ograničenja ---


@pytest.mark.parametrize(
    ("kind", "num_players"),
    [("x", 1), ("eval", 0), ("eval", 5)],
)
def test_start_run_odbija_neispravno(store: ResultStore, kind: str, num_players: int) -> None:
    igrac = store.get_or_create_player("greedy", generation=None, kind="bot", spec="greedy")

    with pytest.raises(ValueError):
        store.start_run(
            igrac,
            kind=kind,
            base_seed=0,
            games_requested=None,
            sort_dice=True,
            num_players=num_players,
        )

    # CHECK u bazi je zadnja obrana i za izravni INSERT mimo ResultStore.
    with pytest.raises(sqlite3.IntegrityError):
        store._db.execute(
            "INSERT INTO runs (player_id, kind, num_players, rules_version, env_version)"
            " VALUES (?, ?, ?, 'v', 'v')",
            (igrac, kind, num_players),
        )


def test_igrac_nepoznate_vrste(store: ResultStore) -> None:
    with pytest.raises(ValueError):
        store.get_or_create_player("x", generation=None, kind="robot", spec="x")
