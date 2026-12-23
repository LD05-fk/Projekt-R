"""Naredba `yamb replay`: korak po korak kroz spremljenu partiju."""

from pathlib import Path
from typing import Annotated

import typer
from rich.console import Console
from rich.prompt import Prompt

from yamb_env.cli import ZADANA_BAZA, DbOption, app, pokreni
from yamb_env.constants import N_DICE
from yamb_env.render import RETCI, STUPCI, render_state
from yamb_env.replay import Frame, replay_game
from yamb_env.store import ResultStore


@app.command("replay")
def replay(
    game_id: Annotated[int, typer.Argument(min=1, max=2**63 - 1, help="Id partije iz baze.")],
    step: Annotated[bool, typer.Option("--step", help="Enter za sljedeći potez.")] = False,
    db: DbOption = ZADANA_BAZA,
) -> None:
    """Prikaži spremljenu partiju potez po potez."""
    pokreni(_prikazi, game_id, step, db)


def _prikazi(game_id: int, step: bool, db: Path) -> None:
    """Učitaj snimku, reproduciraj je i ispiši svaki okvir."""
    with ResultStore(db) as store:
        snimka = store.replay(game_id)
    okviri = replay_game(snimka.seed, snimka.actions, snimka.sort_dice)

    konzola = Console()
    for okvir in okviri:
        # Enter se čeka između okvira, dakle ne prije prvog ni nakon zadnjeg.
        if step and okvir.step > 0:
            Prompt.ask("Enter za sljedeći potez", default="", show_default=False)

        istaknuto = None
        opis = okvir.action_info
        if opis is not None and opis.kind == "write":
            assert opis.col is not None and opis.row is not None  # zbog mypyja; upis ih uvijek ima
            istaknuto = (opis.col, opis.row)

        ploca = render_state(
            okvir.board, okvir.dice, okvir.roll, okvir.announced, highlight=istaknuto
        )
        konzola.print(f"{okvir.step}. {_opis(okvir)}", highlight=False)
        konzola.print(ploca, highlight=False)
        konzola.print()

    konzola.print(f"Konačni rezultat: {okviri[-1].total}", highlight=False)


def _opis(okvir: Frame) -> str:
    """Opis akcije na hrvatskom: „Baca ponovno kockice 1, 3”, „Najava: full”, „Upis: dolje …”."""
    opis = okvir.action_info
    if opis is None:
        return "Početno stanje"

    if opis.kind == "reroll":
        assert opis.mask is not None
        pozicije = []
        for i in range(N_DICE):
            # Bit i u maski znači da se baca kockica i; ljudima ih brojimo od 1.
            if opis.mask & (1 << i):
                pozicije.append(str(i + 1))
        return "Baca ponovno kockice " + ", ".join(pozicije)

    assert opis.row is not None
    redak = RETCI[opis.row]
    if opis.kind == "announce":
        return f"Najava: {redak}"

    assert opis.col is not None
    stupac = STUPCI[opis.col]
    # Bodovi su s ploče, ne iz reward: max i min nose bodove tek kad su upisana oba.
    bodovi = okvir.board[opis.col, opis.row]
    return f"Upis: {stupac} {redak} = {bodovi}"
