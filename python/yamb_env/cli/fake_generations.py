"""Naredba `yamb fake-generations`: 10 „generacija” agenta za razvoj dashboarda."""

from pathlib import Path
from typing import Annotated, Literal

import typer
from rich.console import Console
from rich.table import Table

from yamb_env import players
from yamb_env.cli import ZADANA_BAZA, DbOption, app, pokreni
from yamb_env.cli.eval import _broj
from yamb_env.errors import InvalidConfigError
from yamb_env.evaluate import evaluate
from yamb_env.players import load_player
from yamb_env.store import ResultStore

IME_AGENTA = "fake-agent"


@app.command("fake-generations")
def fake_generations(
    base: Annotated[
        Literal["greedy", "heuristic"] | None,
        typer.Option("--base", help="Zadano heuristic ako postoji, inače greedy."),
    ] = None,
    generations: Annotated[
        str, typer.Option("--generations", help="Raspon a-b ili broj.")
    ] = "1-10",
    games: Annotated[int, typer.Option("--games", min=1)] = 10_000,
    seed: Annotated[int, typer.Option("--seed", min=0, max=2**64 - 1)] = 20261019,
    db: DbOption = ZADANA_BAZA,
) -> None:
    """Evaluiraj `noisy` bota za generacije 1–10 (skill = generacija / 10)."""
    pokreni(_generiraj, base, generations, games, seed, db)


def _raspon(tekst: str) -> tuple[int, int]:
    """Pretvori `"a-b"` ili `"a"` u par (a, b) uz 1 ≤ a ≤ b ≤ 10; inače `InvalidConfigError`."""
    poruka = f"neispravan raspon generacija '{tekst}' (dopušteno a-b ili a, od 1 do 10)"

    # Npr. "3-7" -> 3 i 7; "5" nema crticu, pa je i početak i kraj 5.
    prvi, crtica, drugi = tekst.partition("-")
    if crtica == "":
        drugi = prvi

    try:
        a = int(prvi)
        b = int(drugi)
    except ValueError as e:
        raise InvalidConfigError(poruka) from e
    if not 1 <= a <= b <= 10:
        raise InvalidConfigError(poruka)
    return a, b


def _generiraj(base: str | None, generations: str, games: int, seed: int, db: Path) -> None:
    """Za svaku generaciju jedna evaluacija; na kraju Rich tablica."""
    if base is None:
        if "heuristic" in players._UGRADENI:
            base = "heuristic"
        else:
            base = "greedy"

    # Igrači se učitaju prije otvaranja baze: greška ne smije ostaviti praznu bazu.
    prva, zadnja = _raspon(generations)
    igraci = []
    for g in range(prva, zadnja + 1):
        spec = f"noisy:{base}?skill={g / 10}"
        igraci.append((g, spec, load_player(spec, generation=g)))

    tablica = Table(title="yamb fake-generations")
    for naslov in ("generacija", "skill", "prosjek", "partija", "run_id"):
        tablica.add_column(naslov, justify="right")

    with ResultStore(db) as store:
        for g, spec, igrac in igraci:
            # Isti base_seed za sve: partija i svim generacijama ima isti seed.
            run_id = evaluate(
                igrac,
                store=store,
                name=IME_AGENTA,
                generation=g,
                kind="agent",
                spec=spec,
                games=games,
                base_seed=seed,
            )
            prosjek = float(store.game_totals([run_id])["total"].to_numpy().mean())
            tablica.add_row(str(g), str(g / 10), _broj(prosjek), str(games), str(run_id))

    Console().print(tablica)
