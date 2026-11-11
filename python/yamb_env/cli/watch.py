"""Naredba `yamb watch`: gledanje partije igrača u sučelju v2, odluku po odluku."""

import sys
from typing import Annotated

import typer
from rich.console import Console

from yamb_env.cli import app, pokreni
from yamb_env.cli.play import STIL_PRIMJER
from yamb_env.cli.tui.gledanje import Gledanje
from yamb_env.cli.tui.watch_app import WatchApp
from yamb_env.errors import PlayerSpecError
from yamb_env.players import load_player

PORUKA_BEZ_TERMINALA = (
    "yamb watch radi samo u terminalu: pokreni ga izravno, bez preusmjeravanja ulaza ili izlaza."
)


@app.command("watch")
def watch(
    spec: Annotated[str, typer.Argument(help="Igrač, npr. random ili path/to/agent.py:Agent.")],
    seed: Annotated[int | None, typer.Option("--seed", help="Seed partije.")] = None,
    delay: Annotated[
        float | None,
        typer.Option("--delay", min=0, help="Igraj sam: jedna odluka svakih S sekundi."),
    ] = None,
) -> None:
    """Gledaj kako igrač igra partiju Yamba u terminalu."""
    pokreni(_gledaj, spec, seed, delay)


def _gledaj(spec: str, seed: int | None, delay: float | None) -> None:
    """Učitaj igrača, pokreni WatchApp i nakon izlaska ispiši ishod."""
    try:
        igrac = load_player(spec)
    except PlayerSpecError as e:
        typer.echo(f"Neispravna specifikacija igrača: {e}", err=True)
        raise typer.Exit(1) from e

    if not sys.stdin.isatty() or not sys.stdout.isatty():
        typer.echo(PORUKA_BEZ_TERMINALA, err=True)
        raise typer.Exit(2)

    igra = Gledanje(igrac, igrac.name, seed)
    aplikacija = WatchApp(igra, delay)
    ishod = aplikacija.run()

    console = Console()

    if ishod is not None and ishod.kako == "kraj":
        console.print(f"Kraj partije! Konačni rezultat: {ishod.ukupno}", style="bold")
        console.print("Istu partiju ponovi s: ", end="")
        console.print(f"yamb watch {spec} --seed {ishod.seed}", style=STIL_PRIMJER)
        return

    if ishod is not None and ishod.kako == "greska":
        typer.echo(aplikacija.greska, err=True)
        raise typer.Exit(1)

    if ishod is not None and ishod.kako == "prekid":
        console.print(f"Gledanje prekinuto (seed {ishod.seed}).", style="bold")
        raise typer.Exit(0)

    if ishod is not None and ishod.kako == "ctrl+c":
        console.print(f"Gledanje prekinuto (seed {ishod.seed}).", style="bold")
    raise typer.Exit(1)
