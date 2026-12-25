"""Naredba `yamb dashboard`: pokreće Streamlit aplikaciju nad bazom rezultata."""

import os
import subprocess
import sys
from pathlib import Path
from typing import Annotated

import typer

import yamb_env
from yamb_env.cli import ZADANA_BAZA, DbOption, app


@app.command("dashboard")
def dashboard(
    port: Annotated[int, typer.Option("--port", min=1, max=65535)] = 8501,
    db: DbOption = ZADANA_BAZA,
) -> None:
    """Otvori dashboard s rezultatima u pregledniku."""
    skripta = Path(yamb_env.__file__).parent / "dashboard" / "app.py"
    # Streamlit je zaseban proces, pa mu se baza predaje varijablom okruženja.
    # Puna putanja vrijedi iz bilo koje mape.
    okruzenje = {**os.environ, "YAMB_DB": str(db.resolve())}
    naredba = [
        sys.executable,
        "-m",
        "streamlit",
        "run",
        str(skripta),
        "--server.port",
        str(port),
        "--server.headless",
        "true",
    ]

    typer.echo(f"Dashboard: http://localhost:{port} (Ctrl+C za kraj)")
    try:
        proces = subprocess.run(naredba, env=okruzenje)
    except KeyboardInterrupt:
        # Ctrl+C je uobičajen način gašenja, a ne greška.
        raise typer.Exit(0) from None
    # Ako se Streamlit nije uspio pokrenuti (npr. zauzet port), prenesi njegov kod.
    raise typer.Exit(proces.returncode)
