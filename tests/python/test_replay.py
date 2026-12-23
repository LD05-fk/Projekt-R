"""Potpunost snimki (EVAL-03-TEST): iz svake spremljene partije dobije se točno ista partija.

Snimka koja se ne reproducira znači da okružje nije determinističko ili da je snimka
pokvarena. Pokvarene snimke, nepostojeća partija i `--step` su u `test_replay_unit.py`.
"""

from pathlib import Path
from typing import Any

import numpy as np
import pytest
from numpy.typing import NDArray
from typer.testing import CliRunner

from yamb_env.cli import app
from yamb_env.errors import ReplayError, StoreError
from yamb_env.replay import replay_game
from yamb_env.store import ResultStore

RUNNER = CliRunner(env={"NO_COLOR": "1", "COLUMNS": "120"})
PARTIJA = 1000


def evaluiraj(db: Path, *argumenti: str) -> None:
    rez = RUNNER.invoke(app, ["eval", *argumenti, "--seed", "11", "--db", str(db)])
    assert rez.exit_code == 0, rez.output


def yamb_replay(db: Path, game_id: int) -> Any:
    return RUNNER.invoke(app, ["replay", str(game_id), "--db", str(db)])


def prva_razlika(ploca: NDArray[np.int16], spremljeno: NDArray[np.int64]) -> str:
    """Prvo polje koje se razlikuje, za poruku o neuspjehu."""
    for col in range(4):
        for row in range(14):
            if ploca[col, row] != spremljeno[col, row]:
                return (
                    f"polje ({col}, {row}): snimka {ploca[col, row]}, baza {spremljeno[col, row]}"
                )
    return "sva polja su ista"


@pytest.mark.parametrize(
    ("argumenti", "sort_dice"),
    [
        (["greedy"], True),  # nikad ne baca ponovno
        (["random"], True),  # puno ponovnih bacanja i najava
        (["random", "--unsorted"], False),
    ],
    ids=["greedy", "random", "random-unsorted"],
)
def test_svaka_snimka_daje_spremljenu_partiju(
    tmp_path: Path, argumenti: list[str], sort_dice: bool
) -> None:
    db = tmp_path / "yamb.db"
    evaluiraj(db, *argumenti, "--games", str(PARTIJA))

    with ResultStore(db) as store:
        run_id = store.runs()["run_id"][0]
        partije = store.game_totals([run_id])
        polja = store.game_cells(run_id)
        assert partije.height == PARTIJA

        for partija in partije.iter_rows(named=True):
            game_id = partija["game_id"]
            opis = f"game_id {game_id}, seed {partija['seed']}"

            snimka = store.replay(game_id)
            assert snimka.sort_dice is sort_dice, opis
            okviri = replay_game(snimka.seed, snimka.actions, snimka.sort_dice)

            assert len(okviri) == len(snimka.actions) + 1, opis
            assert okviri[0].action is None, opis
            assert (okviri[0].board == -1).all(), opis

            # Polja su sortirana po game_id, col, row, a svaka partija ima ih 56.
            pocetak = polja["game_id"].search_sorted(game_id)
            spremljeno = polja["score"].slice(pocetak, 56).to_numpy().reshape(4, 14)
            zadnji = okviri[-1]
            razlika = prva_razlika(zadnji.board, spremljeno)
            assert np.array_equal(zadnji.board, spremljeno), f"{opis}, {razlika}"
            assert zadnji.total == partija["total"], f"{opis}, {razlika}"


def test_snimka_ovisi_o_prikazu_kockica(tmp_path: Path) -> None:
    db = tmp_path / "yamb.db"
    evaluiraj(db, "random", "--games", "1")
    with ResultStore(db) as store:
        snimka = store.replay(1)

    prava = replay_game(snimka.seed, snimka.actions, snimka.sort_dice)[-1]
    try:
        kriva = replay_game(snimka.seed, snimka.actions, not snimka.sort_dice)[-1]
    except ReplayError:
        return
    assert not np.array_equal(kriva.board, prava.board)


def test_yamb_replay_ispisuje_spremljeni_rezultat(tmp_path: Path) -> None:
    db = tmp_path / "yamb.db"
    evaluiraj(db, "random", "--games", "1")
    with ResultStore(db) as store:
        partija = store.game_totals([1]).row(0, named=True)

    rez = yamb_replay(db, partija["game_id"])

    assert rez.exit_code == 0, rez.output
    assert rez.stdout.endswith(f"Konačni rezultat: {partija['total']}\n")


def test_evaluacija_bez_snimki(tmp_path: Path) -> None:
    db = tmp_path / "yamb.db"
    evaluiraj(db, "greedy", "--games", "10", "--no-replays")

    with ResultStore(db) as store, pytest.raises(StoreError, match="nema snimku"):
        store.replay(1)

    rez = yamb_replay(db, 1)
    assert rez.exit_code == 1
    assert rez.stderr == "Partija 1 nema snimku\n"
