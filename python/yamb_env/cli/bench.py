"""Naredba `yamb bench`: mjeri koraka/s za `YambVecEnv` s nasumičnim dopuštenim akcijama."""

import json
import math
import os
import platform
import time
from typing import Annotated, Literal

import typer
from rich.console import Console
from rich.table import Table

import yamb_env
from yamb_env import YambVecEnv
from yamb_env.cli import ZADANA_BAZA, DbOption, app, pokreni

SEED_MJERENJA = 20261019
KORACI_ZAGRIJAVANJA = 10


@app.command("bench")
def bench(
    num_envs: Annotated[int, typer.Option("--num-envs")] = 4096,
    steps: Annotated[int, typer.Option("--steps")] = 20_000_000,
    threads: Annotated[int, typer.Option("--threads", help="0 = sve jezgre.")] = 0,
    obs_mode: Annotated[Literal["dict", "flat"], typer.Option("--obs-mode")] = "dict",
    json_izlaz: Annotated[bool, typer.Option("--json", help="Ispiši jedan JSON objekt.")] = False,
    db: DbOption = ZADANA_BAZA,  # zajednički argument; bench ga ne koristi
) -> None:
    """Izmjeri brzinu vektoriziranog okružja (koraka u sekundi)."""
    pokreni(_mjeri, num_envs, steps, threads, obs_mode, json_izlaz)


def _mjeri(num_envs: int, steps: int, threads: int, obs_mode: str, json_izlaz: bool) -> None:
    """Petlja mjerenja i ispis rezultata."""
    env = YambVecEnv(num_envs, obs_mode=obs_mode, num_threads=threads)
    env.reset(seed=SEED_MJERENJA)

    for _ in range(KORACI_ZAGRIJAVANJA):
        env.step(env.sample_legal_actions())

    poziva = math.ceil(steps / num_envs)
    zavrsenih = 0
    pocetak = time.perf_counter()
    for _ in range(poziva):
        _, _, term, _, _ = env.step(env.sample_legal_actions())
        zavrsenih += int(term.sum())
    trajanje = time.perf_counter() - pocetak

    stvarni_koraci = poziva * num_envs
    if threads == 0:
        dretvi = os.cpu_count() or 1
    else:
        dretvi = threads

    cpu = _cpu()
    rezultat = {
        "steps_per_sec": stvarni_koraci / trajanje,
        "games_per_sec": zavrsenih / trajanje,
        "num_envs": num_envs,
        "threads": dretvi,
        "steps": stvarni_koraci,
        "seconds": trajanje,
        "obs_mode": obs_mode,
        "cpu": cpu,
        "yamb_env_version": yamb_env.__version__,
    }

    if json_izlaz:
        print(json.dumps(rezultat))
        return

    tablica = Table(title="yamb bench")
    tablica.add_column("postavka")
    tablica.add_column("vrijednost", justify="right")
    tablica.add_row("num_envs", str(num_envs))
    tablica.add_row("obs_mode", obs_mode)
    tablica.add_row("dretve", str(dretvi))
    tablica.add_row("procesor", cpu)
    tablica.add_row("koraka", f"{stvarni_koraci:,}")
    tablica.add_row("trajanje (s)", f"{trajanje:,.2f}")
    tablica.add_row("koraka/s", f"{rezultat['steps_per_sec']:,.0f}")
    tablica.add_row("završenih partija/s", f"{rezultat['games_per_sec']:,.0f}")
    Console().print(tablica)


def _cpu() -> str:
    """Naziv procesora: redak `model name` iz /proc/cpuinfo, inače `platform.processor()`."""
    # 1. Linux
    try:
        with open("/proc/cpuinfo", encoding="utf-8") as f:
            for redak in f:
                if redak.startswith("model name"):
                    return redak.split(":", 1)[1].strip()
    except OSError:
        pass

    naziv = platform.processor()
    if naziv:
        return naziv
    return "nepoznato"
