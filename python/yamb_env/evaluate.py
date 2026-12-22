"""Evaluacija igrača na mnogo partija sa zajedničkim seedovima; rezultati idu u bazu."""

import json
import multiprocessing
import signal
from collections.abc import Callable
from functools import partial
from typing import Any

import numpy as np
from numpy.typing import NDArray
from rich.console import Console
from rich.progress import BarColumn, MofNCompleteColumn, Progress, ProgressColumn, Task
from rich.text import Text

from yamb_env.actions import decode
from yamb_env.constants import N_COLS, N_ROWS
from yamb_env.env import YambEnv
from yamb_env.players import Player, load_player, obs_mode_of
from yamb_env.seeding import game_seed
from yamb_env.store import GameRecord, ResultStore
from yamb_env.vec_env import YambVecEnv

VELICINA_SERIJE = 500  # add_games piše u serijama (jedna transakcija po seriji)
MAX_MJESTA = 4096  # najviše istovremenih partija u _batch
KOMAD_PROCESA = 250  # partija po zadatku u poolu procesa

_igrac: Player | None = None  # igrač u radnom procesu (puni ga _init_radnik)


class _Brzina(ProgressColumn):
    """Stupac trake napretka: partija u sekundi."""

    def render(self, task: Task) -> Text:
        brzina = task.finished_speed or task.speed
        if brzina is None:
            return Text("")
        return Text(f"{brzina:.0f} partija/s")


def cell_turns_rolls(actions: bytes) -> tuple[NDArray[np.int8], NDArray[np.int8]]:
    """Iz snimke: redni broj upisa (`turns`) i bacanje upisa (`rolls`) za svako polje."""
    turns = np.full((N_COLS, N_ROWS), -1, dtype=np.int8)
    rolls = np.full((N_COLS, N_ROWS), -1, dtype=np.int8)

    upis = 0  # redni broj poteza; svaki potez završava točno jednim upisom
    bacanje = 1  # prvo bacanje poteza nije u snimci, pa brojač kreće od 1

    for akcija in actions:
        opis = decode(akcija)
        if opis.kind == "reroll":
            bacanje += 1
        elif opis.kind == "write":
            turns[opis.col, opis.row] = upis
            rolls[opis.col, opis.row] = bacanje
            upis += 1
            bacanje = 1
        # Najava ne mijenja ni bacanje ni upis.

    return turns, rolls


def evaluate(
    player: Player,
    *,
    store: ResultStore,
    name: str,
    generation: int | None = None,
    kind: str = "bot",
    spec: str = "",
    games: int = 10_000,
    base_seed: int = 20261019,
    workers: int = 16,
    replays: bool = True,
    label: str | None = None,
    sort_dice: bool = True,
    player_args: dict[str, Any] | None = None,
) -> int:
    """Odigraj `games` partija i spremi ih kao jedan run; vraća `run_id`."""
    if player_args is None:
        player_args = {}

    igra_batch = hasattr(player, "act_batch")
    if not igra_batch:
        # Radni procesi sami stvaraju igrača. Probaj ovdje, prije pisanja u bazu: kad bi to
        # puklo tek u njima, Pool bi zauvijek pokretao nove procese i program bi visio.
        load_player(spec, generation=generation, **player_args)

    # Ključevi idu abecedno, da isti argumenti uvijek daju isti tekst u bazi.
    spec_za_bazu = spec
    if player_args:
        spec_za_bazu = spec + " " + json.dumps(player_args, sort_keys=True)

    player_id = store.get_or_create_player(
        name, generation=generation, kind=kind, spec=spec_za_bazu
    )
    run_id = store.start_run(
        player_id,
        kind="eval",
        base_seed=base_seed,
        games_requested=games,
        sort_dice=sort_dice,
        label=label,
    )

    hrpa: list[GameRecord] = []  # odigrane partije koje još nisu u bazi

    # Traka ide na stderr, da se ne miješa s rezultatom naredbe.
    traka = Progress(BarColumn(), MofNCompleteColumn(), _Brzina(), console=Console(stderr=True))
    zadatak = traka.add_task("partije", total=games)

    def isprazni_hrpu() -> None:
        store.add_games(run_id, hrpa)
        hrpa.clear()

    def spremi(zapis: GameRecord) -> None:
        if zapis.actions is not None:
            zapis.turns, zapis.rolls = cell_turns_rolls(zapis.actions)
        # Snimku brišemo tek sad, jer su turns i rolls izračunati iz nje.
        if not replays:
            zapis.actions = None

        hrpa.append(zapis)
        if len(hrpa) >= VELICINA_SERIJE:
            isprazni_hrpu()
        traka.advance(zadatak)

    try:
        with traka:
            if igra_batch:
                _batch(player, games, base_seed, workers, sort_dice, spremi)
            else:
                _po_partiji(
                    spec, generation, player_args, games, base_seed, workers, sort_dice, spremi
                )
        isprazni_hrpu()
        store.finish_run(run_id)
    except BaseException:
        # BaseException hvata i Ctrl+C. finally: run je "failed" i kad spremanje hrpe ne uspije.
        try:
            isprazni_hrpu()
        finally:
            store.finish_run(run_id, "failed")
        raise

    return run_id


def _batch(
    player: Any,
    games: int,
    base_seed: int,
    workers: int,
    sort_dice: bool,
    spremi: Callable[[GameRecord], None],
) -> None:
    """Put za `BatchPlayer`: jedan `YambVecEnv`, autoreset mapiran na `game_index`."""
    n = min(games, MAX_MJESTA)
    env = YambVecEnv(n, sort_dice=sort_dice, num_threads=workers, obs_mode=obs_mode_of(player))
    obs, info = env.reset(seed=base_seed)

    # Za svako mjesto ("stol"): broj završenih partija i snimka partije koja je u tijeku.
    zavrsenih = []
    snimke = []
    for _ in range(n):
        zavrsenih.append(0)
        snimke.append(bytearray())

    spremljeno = 0
    while spremljeno < games:
        akcije = player.act_batch(obs, info["action_mask"])
        obs, _, _, _, info = env.step(akcije)
        for j in range(n):
            snimke[j].append(int(akcije[j]))

        kraj = info["final_info"]
        for j in range(n):
            if not info["_final_info"][j]:
                continue

            # Npr. n = 3: mjesto 1 redom igra partije 1, 4, 7, ...
            game_index = j + zavrsenih[j] * n
            seed = int(kraj["seed"][j])
            assert seed == game_seed(base_seed, game_index), (
                f"mjesto {j}: seed ne odgovara partiji {game_index}"
            )

            # Partije s indeksom games i dalje nitko nije tražio; odigraju se, ali ne spremaju.
            if game_index < games:
                spremi(
                    GameRecord(
                        game_index=game_index,
                        seed=seed,
                        total=int(kraj["total"][j]),
                        upper_bonus_count=int(kraj["upper_bonus_count"][j]),
                        zero_count=int(kraj["zero_count"][j]),
                        announce_success=int(kraj["announce_success"][j]),
                        cells=info["episode_cells"][j],
                        actions=bytes(snimke[j]),
                    )
                )
                spremljeno += 1

            snimke[j].clear()
            zavrsenih[j] += 1

    env.close()


def _init_radnik(spec: str, generation: int | None, player_args: dict[str, Any]) -> None:
    """Jednom po procesu: učitaj igrača (objekt se ne šalje procesima, ne prolazi pickle)."""
    global _igrac
    # Ctrl+C dobiju svi procesi; radnici ga ignoriraju, a prekid rješava glavni proces.
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    _igrac = load_player(spec, generation=generation, **player_args)


def _odigraj(i: int, base_seed: int, sort_dice: bool) -> GameRecord:
    """Jedna partija `game_index = i` u radnom procesu."""
    assert _igrac is not None, "_init_radnik nije pozvan"
    env = YambEnv(sort_dice=sort_dice, obs_mode=obs_mode_of(_igrac))

    _igrac.reset()
    # Isti seed kao u _batch, pa oba puta igraju iste kockice.
    obs, info = env.reset(seed=game_seed(base_seed, i))
    gotovo = False
    while not gotovo:
        akcija = _igrac.act(obs, info["action_mask"])
        obs, _, gotovo, _, info = env.step(akcija)

    partija = info["episode"]
    return GameRecord(
        game_index=i,
        seed=partija["seed"],
        total=partija["total"],
        upper_bonus_count=partija["upper_bonus_count"],
        zero_count=partija["zero_count"],
        announce_success=partija["announce_success"],
        cells=partija["cells"],
        actions=partija["actions"],
    )


def _odigraj_komad(komad: range, base_seed: int, sort_dice: bool) -> list[GameRecord]:
    """Paket partija u radnom procesu; na razini modula je da je pool može pozvati."""
    zapisi = []
    for i in komad:
        zapisi.append(_odigraj(i, base_seed, sort_dice))
    return zapisi


def _po_partiji(
    spec: str,
    generation: int | None,
    player_args: dict[str, Any],
    games: int,
    base_seed: int,
    workers: int,
    sort_dice: bool,
    spremi: Callable[[GameRecord], None],
) -> None:
    """Put po partiji: `workers` procesa, svaki s vlastitim igračem i `YambEnv`."""
    # "spawn" pokreće čiste procese; "fork" bi kopirao i rayon dretve pa bi se mogao zaglaviti.
    kontekst = multiprocessing.get_context("spawn")

    # Npr. games = 600 daje pakete 0-249, 250-499 i 500-599.
    komadi = []
    for pocetak in range(0, games, KOMAD_PROCESA):
        kraj = min(pocetak + KOMAD_PROCESA, games)
        komadi.append(range(pocetak, kraj))

    odigraj_komad = partial(_odigraj_komad, base_seed=base_seed, sort_dice=sort_dice)

    # Izlaz iz bloka with uvijek zaustavi procese (terminate), i nakon Ctrl+C.
    with kontekst.Pool(
        workers, initializer=_init_radnik, initargs=(spec, generation, player_args)
    ) as pool:
        # Paketi stižu redom kojim su gotovi; svaki zapis nosi svoj game_index.
        for zapisi in pool.imap_unordered(odigraj_komad, komadi):
            for zapis in zapisi:
                spremi(zapis)
