"""Unit testovi snimki (EVAL-03-BE): `replay_game`, `ResultStore.replay` i `yamb replay`.

Reprodukcija velikog broja partija je u EVAL-03-TEST.
"""

from pathlib import Path
from typing import Any

import pytest
from typer.testing import CliRunner

from tests.python.cli_helpers import odigraj_bota
from yamb_env.cli import app
from yamb_env.errors import InvalidActionError, ReplayError, StoreError
from yamb_env.replay import replay_game
from yamb_env.store import GameRecord, ResultStore

RUNNER = CliRunner(env={"NO_COLOR": "1", "COLUMNS": "120"})

SEED = 1  # početne kockice: 2 2 5 5 6
BACI_1_3 = 5
UPIS_SLOBODNA_5 = 64
UPIS_SLOBODNA_MAX = 66
NAJAVA_FULL = 99
UPIS_NAJAVA_FULL = 85

PRVI_POTEZ_GREEDY = """\
1. Upis: slobodna dva para = 24
┌─────────────┬───────┬───────┬──────────┬────────┐
│             │ dolje │  gore │ slobodna │ najava │
├─────────────┼───────┼───────┼──────────┼────────┤
│ 1           │       │       │          │        │
│ 2           │       │       │          │        │
│ 3           │       │       │          │        │
│ 4           │       │       │          │        │
│ 5           │       │       │          │        │
│ 6           │       │       │          │        │
│ zbroj 1–6   │     0 │     0 │        0 │      0 │
│ bonus       │     0 │     0 │        0 │      0 │
├─────────────┼───────┼───────┼──────────┼────────┤
│ max         │       │       │          │        │
│ min         │       │       │          │        │
│ srednji     │     0 │     0 │        0 │      0 │
├─────────────┼───────┼───────┼──────────┼────────┤
│ dva para    │       │       │      *24 │        │
│ tris        │       │       │          │        │
│ skala       │       │       │          │        │
│ full        │       │       │          │        │
│ poker       │       │       │          │        │
│ yamb        │       │       │          │        │
│ zbroj donji │     0 │     0 │       24 │      0 │
├─────────────┼───────┼───────┼──────────┼────────┤
│ ukupno      │     0 │     0 │       24 │      0 │
└─────────────┴───────┴───────┴──────────┴────────┘
UKUPNO: 24
kockice: 1 2 2 4 6
bacanje 1/3
najava: —
"""


def spremi_partiju(db: Path, seed: int, actions: bytes | None, *, sort_dice: bool = True) -> int:
    """Spremi jednu partiju u novu bazu i vrati njezin id."""
    with ResultStore(db) as store:
        igrac = store.get_or_create_player("greedy", generation=None, kind="bot", spec="greedy")
        run = store.start_run(
            igrac, kind="eval", base_seed=0, games_requested=1, sort_dice=sort_dice
        )
        store.add_games(run, [GameRecord(game_index=0, seed=seed, total=0, actions=actions)])
        return int(store.game_totals([run])["game_id"][0])


def yamb_replay(db: Path, *argumenti: str, **kwargs: Any) -> Any:
    return RUNNER.invoke(app, ["replay", *argumenti, "--db", str(db)], **kwargs)


def test_tri_akcije_daju_cetiri_okvira() -> None:
    okviri = replay_game(SEED, bytes([NAJAVA_FULL, BACI_1_3, UPIS_NAJAVA_FULL]))

    assert [o.step for o in okviri] == [0, 1, 2, 3]
    assert okviri[0].action is None
    assert okviri[0].action_info is None

    vrste = []
    for okvir in okviri[1:]:
        assert okvir.action_info is not None
        vrste.append(okvir.action_info.kind)
    assert vrste == ["announce", "reroll", "write"]

    assert [o.announced for o in okviri] == [-1, 11, 11, -1]
    assert okviri[2].roll == 2


def test_pokvarena_snimka_javlja_indeks_akcije() -> None:
    # Drugi upis ide u već popunjeno polje.
    with pytest.raises(ReplayError, match="na indeksu 1") as greska:
        replay_game(SEED, bytes([UPIS_SLOBODNA_5, UPIS_SLOBODNA_5]))
    assert greska.value.code == "REPLAY_MISMATCH"

    with pytest.raises(InvalidActionError):
        replay_game(SEED, bytes([200]))


def test_store_vraca_spremljenu_snimku(tmp_path: Path) -> None:
    db = tmp_path / "yamb.db"
    akcije = bytes([BACI_1_3, UPIS_SLOBODNA_5])
    # Seed iznad 2**63 u bazi je negativan; sort_dice=False nije zadana vrijednost.
    game_id = spremi_partiju(db, 2**64 - 1, akcije, sort_dice=False)

    with ResultStore(db) as store:
        snimka = store.replay(game_id)

    assert snimka.seed == 2**64 - 1
    assert snimka.sort_dice is False
    assert snimka.actions == akcije


def test_partija_bez_snimke_i_nepostojeca(tmp_path: Path) -> None:
    db = tmp_path / "yamb.db"
    game_id = spremi_partiju(db, SEED, None)

    with ResultStore(db) as store:
        with pytest.raises(StoreError, match=f"Partija {game_id} nema snimku"):
            store.replay(game_id)

    rez = yamb_replay(db, "999")
    assert rez.exit_code == 1
    assert "Partija 999 ne postoji" in rez.stderr


def test_ispis_opisa_i_ploce(tmp_path: Path) -> None:
    db = tmp_path / "yamb.db"
    akcije = bytes([UPIS_SLOBODNA_MAX, BACI_1_3, UPIS_SLOBODNA_5, NAJAVA_FULL])
    game_id = spremi_partiju(db, SEED, akcije)

    # Pet okvira, dakle četiri Entera između njih.
    rez = yamb_replay(db, str(game_id), "--step", input="\n" * 4)

    assert rez.exit_code == 0, rez.output
    assert rez.stdout.count("Enter za sljedeći potez") == 4
    assert "0. Početno stanje" in rez.stdout
    # max sam za sebe ne donosi bodove (reward 0), ali opis mora pokazati upisanih 20.
    assert "1. Upis: slobodna max = 20\n" in rez.stdout
    assert "*20" in rez.stdout
    assert "2. Baca ponovno kockice 1, 3\n" in rez.stdout
    assert "4. Najava: full\n" in rez.stdout


def test_ispis_cijele_partije_greedy(tmp_path: Path) -> None:
    db = tmp_path / "yamb.db"
    akcije, total = odigraj_bota("greedy", SEED)
    game_id = spremi_partiju(db, SEED, bytes(akcije))

    rez = yamb_replay(db, str(game_id))

    assert rez.exit_code == 0, rez.output
    assert PRVI_POTEZ_GREEDY in rez.stdout
    assert rez.stdout.count("UKUPNO:") == len(akcije) + 1
    assert rez.stdout.endswith(f"Konačni rezultat: {total}\n")
