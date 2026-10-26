"""Naredba `yamb`: Typer aplikacija, zajednička opcija `--db` i obrada grešaka."""

from collections.abc import Callable
from pathlib import Path
from typing import Annotated, Any

import typer

from yamb_env.errors import YambError

app = typer.Typer(
    name="yamb",
    no_args_is_help=True,
    help="Yamb okružje: igra, evaluacija, turniri i dashboard.",
)


@app.callback()
def main() -> None:
    """Yamb okružje: igra, evaluacija, turniri i dashboard."""

    # Prazan callback drži `yamb` kao grupu naredbi i dok postoji samo `play`
    # (inače Typer `yamb play` pretvori u `yamb`).


ZADANA_BAZA = Path("results/yamb.db")
DbOption = Annotated[Path, typer.Option("--db", envvar="YAMB_DB", help="SQLite baza rezultata.")]


def pokreni(funkcija: Callable[..., Any], *argumenti: Any) -> Any:
    """Pozovi tijelo naredbe; `YambError` ispiši na hrvatskom u stderr i izađi s kodom 1."""
    try:
        return funkcija(*argumenti)
    except YambError as e:
        typer.echo(str(e), err=True)
        raise typer.Exit(1) from e


# naredbe se registriraju pri uvozu svojih modula (moraju biti ispod `app`)
from yamb_env.cli import play  # noqa: E402, F401
