"""Snimke partija (seed + akcije) i reprodukcija u okvire: jedan igrač i 2–4 igrača."""

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from yamb_env import _core
from yamb_env.actions import ActionInfo, decode


@dataclass(frozen=True)
class Replay:
    """Snimka partije: seed, način prikaza kockica i 1 bajt po akciji."""

    seed: int
    sort_dice: bool
    actions: bytes


@dataclass(frozen=True)
class Frame:
    """Stanje nakon jedne akcije (ili početno, s `action=None`)."""

    step: int
    action: int | None
    action_info: ActionInfo | None
    board: NDArray[np.int16]  # int16[4, 14]
    dice: NDArray[np.uint8]  # uint8[5]
    roll: int
    announced: int  # -1 = nema najave
    reward: int
    total: int


def replay_game(seed: int, actions: bytes, sort_dice: bool = True) -> list[Frame]:
    """Odigraj snimku ponovno i vrati sve okvire; nedopuštena akcija baca `ReplayError`."""
    okviri = []
    for podaci in _core.replay_frames(seed, actions, sort_dice):
        akcija = podaci["action"]

        # Početni okvir nema akciju, pa nema ni opisa.
        opis = None
        if akcija is not None:
            opis = decode(akcija)

        okvir = Frame(
            step=podaci["step"],
            action=akcija,
            action_info=opis,
            board=podaci["board"],
            dice=podaci["dice"],
            roll=podaci["roll"],
            announced=podaci["announced"],
            reward=podaci["reward"],
            total=podaci["total"],
        )
        okviri.append(okvir)
    return okviri


@dataclass(frozen=True)
class MultiReplay:
    """Snimka partije više igrača: seed po sjedalu i sve akcije redom poteza."""

    seeds: list[int]
    sort_dice: bool
    actions: bytes


@dataclass(frozen=True)
class MultiFrame:
    """Stanje nakon jedne akcije; `seat`, `dice`, `roll`, `announced` su sjedala koje je igralo."""

    step: int
    seat: int
    action: int | None
    action_info: ActionInfo | None
    boards: NDArray[np.int16]  # int16[n, 4, 14]
    dice: NDArray[np.uint8]  # uint8[5]
    roll: int
    announced: int  # -1 = nema najave
    reward: int  # dense nagrada
    totals: NDArray[np.int32]  # int32[n]


def replay_match(seeds: list[int], actions: bytes, sort_dice: bool = True) -> list[MultiFrame]:
    """Ponovno odigraj partiju više igrača; nedopuštena akcija baca `ReplayError`."""
    okviri = []
    for podaci in _core.replay_match_frames(seeds, actions, sort_dice):
        akcija = podaci["action"]

        # Početni okvir nema akciju, pa nema ni opisa.
        opis = None
        if akcija is not None:
            opis = decode(akcija)

        okvir = MultiFrame(
            step=podaci["step"],
            seat=podaci["seat"],
            action=akcija,
            action_info=opis,
            boards=podaci["boards"],
            dice=podaci["dice"],
            roll=podaci["roll"],
            announced=podaci["announced"],
            reward=podaci["reward"],
            totals=podaci["totals"],
        )
        okviri.append(okvir)
    return okviri
