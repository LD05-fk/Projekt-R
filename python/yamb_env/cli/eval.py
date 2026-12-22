"""Naredba `yamb eval`: evaluacija igrača i sažetak rezultata."""

import json
import math
import time
from pathlib import Path
from typing import Annotated, Any, Literal

import numpy as np
import typer
from numpy.typing import NDArray
from rich.console import Console
from rich.markup import escape
from rich.table import Table
from scipy import stats as sps

from yamb_env.cli import ZADANA_BAZA, DbOption, app, pokreni
from yamb_env.evaluate import evaluate
from yamb_env.players import load_player
from yamb_env.store import ResultStore

UGRADENI_BOTOVI = ("random", "greedy", "heuristic")


@app.command("eval")
def eval_naredba(
    spec: Annotated[str, typer.Argument(help="Igrač, npr. greedy ili agent.py:Agent.")],
    name: Annotated[str | None, typer.Option("--name")] = None,
    generation: Annotated[int | None, typer.Option("--generation")] = None,
    games: Annotated[int, typer.Option("--games", min=1)] = 10_000,
    seed: Annotated[int, typer.Option("--seed", min=0, max=2**64 - 1)] = 20261019,
    workers: Annotated[int, typer.Option("--workers", min=1)] = 16,
    player_arg: Annotated[
        list[str] | None, typer.Option("--player-arg", help="K=V, može više puta.")
    ] = None,
    no_replays: Annotated[bool, typer.Option("--no-replays")] = False,
    label: Annotated[str | None, typer.Option("--label")] = None,
    unsorted: Annotated[bool, typer.Option("--unsorted")] = False,
    kind: Annotated[
        Literal["bot", "agent"] | None, typer.Option("--kind", help="bot ili agent.")
    ] = None,
    db: DbOption = ZADANA_BAZA,
) -> None:
    """Evaluiraj igrača na mnogo partija i spremi rezultate u bazu."""
    pokreni(
        _evaluiraj,
        spec,
        name,
        generation,
        games,
        seed,
        workers,
        player_arg or [],
        no_replays,
        label,
        unsorted,
        kind,
        db,
    )


def _evaluiraj(
    spec: str,
    name: str | None,
    generation: int | None,
    games: int,
    seed: int,
    workers: int,
    player_arg: list[str],
    no_replays: bool,
    label: str | None,
    unsorted: bool,
    kind: str | None,
    db: Path,
) -> None:
    """Učitaj igrača, pokreni `evaluate` i ispiši sažetak."""
    player_args = _argumenti(player_arg)

    # Prije otvaranja baze: kriv spec ne smije ostaviti prazan run.
    igrac = load_player(spec, generation=generation, **player_args)

    if kind is None:
        kind = _vrsta(spec)
    if name is None:
        name = igrac.name
    if generation is None:
        generation = igrac.generation

    with ResultStore(db) as store:
        pocetak = time.perf_counter()
        try:
            run_id = evaluate(
                igrac,
                store=store,
                name=name,
                generation=generation,
                kind=kind,
                spec=spec,
                games=games,
                base_seed=seed,
                workers=workers,
                replays=not no_replays,
                label=label,
                sort_dice=not unsorted,
                player_args=player_args,
            )
        except KeyboardInterrupt:
            _ispisi_prekid(store, name)
            raise typer.Exit(1) from None
        sekunde = time.perf_counter() - pocetak
        totali = store.game_totals([run_id])["total"].to_numpy()

    _sazetak(totali, name, generation, run_id, sekunde)


def _ispisi_prekid(store: ResultStore, name: str) -> None:
    """Poruka nakon Ctrl+C; `evaluate` je run već označio kao failed."""
    runovi = store.runs(player_name=name)
    if runovi.height == 0:
        typer.echo("Evaluacija prekinuta prije početka.", err=True)
        return
    run = runovi.row(0, named=True)  # najnoviji je prvi
    typer.echo(
        f"Evaluacija prekinuta: run {run['run_id']} označen kao failed,"
        f" spremljeno {run['games_done']} partija.",
        err=True,
    )


def _argumenti(player_arg: list[str]) -> dict[str, Any]:
    """Popis tekstova "ključ=vrijednost" kao rječnik argumenata igrača."""
    argumenti: dict[str, Any] = {}
    for tekst in player_arg:
        # Dijeli se na prvom "=", pa vrijednost smije sadržavati "=".
        kljuc, jednako, vrijednost = tekst.partition("=")
        if kljuc == "" or jednako == "":
            raise typer.BadParameter(f"--player-arg mora biti K=V, a ne {tekst!r}")
        if kljuc in ("spec", "generation"):
            raise typer.BadParameter(f"--player-arg ne može postaviti {kljuc!r}")
        argumenti[kljuc] = _vrijednost(vrijednost)
    return argumenti


def _vrijednost(tekst: str) -> Any:
    """Vrijednost `--player-arg` (D47): JSON ako se da pročitati, inače tekst."""
    try:
        return json.loads(tekst)
    except json.JSONDecodeError:
        return tekst


def _vrsta(spec: str) -> str:
    """`bot` za ugrađene (`random`, `greedy`, `heuristic`, `noisy:…`), inače `agent`."""
    if spec in UGRADENI_BOTOVI or spec.startswith("noisy:"):
        return "bot"
    return "agent"


def _sazetak(
    totali: NDArray[np.int64], igrac: str, generacija: int | None, run_id: int, sekunde: float
) -> None:
    """Rich tablica: prosjek ± pola širine 95 % CI, std, medijan, p10, p90, partija/s."""
    n = len(totali)
    prosjek = float(np.mean(totali))
    p10, medijan, p90 = np.percentile(totali, [10, 50, 90])

    # Iz jedne partije se ne vidi koliko bodovi variraju, pa nema ni std ni intervala.
    std_tekst = "-"
    pola_tekst = "-"
    if n > 1:
        std = float(np.std(totali, ddof=1))
        granica = float(sps.t.ppf(0.975, n - 1))  # za velik n oko 1,96
        std_tekst = _broj(std)
        pola_tekst = _broj(granica * std / math.sqrt(n))

    generacija_tekst = "-"
    if generacija is not None:
        generacija_tekst = str(generacija)

    tablica = Table(title="yamb eval")
    tablica.add_column("podatak")
    tablica.add_column("vrijednost", justify="right")
    tablica.add_row("igrač", escape(igrac))
    tablica.add_row("generacija", generacija_tekst)
    tablica.add_row("run", str(run_id))
    tablica.add_row("partija", str(n))
    tablica.add_row("prosjek (95 % CI)", f"{_broj(prosjek)} ± {pola_tekst}")
    tablica.add_row("std", std_tekst)
    tablica.add_row("medijan", _broj(medijan))
    tablica.add_row("p10", _broj(p10))
    tablica.add_row("p90", _broj(p90))
    tablica.add_row("trajanje (s)", _broj(sekunde))
    tablica.add_row("partija/s", _broj(n / sekunde))
    Console().print(tablica)


def _broj(x: float) -> str:
    """Jedna decimala i decimalni zarez, npr. 598,3."""
    return f"{x:.1f}".replace(".", ",")
