"""Zajednička postavka testova: `hypothesis` profili i fixture `make_records`.

Oba profila vrte 200 primjera po svojstvu, bez vremenskog ograničenja po primjeru (jedan
primjer odigra do 300 akcija). U CI-ju (`CI` je postavljen) profil je deterministički, kao i
ostali testovi; lokalno svako pokretanje istražuje nove primjere. Profil se može izabrati i
ručno: `HYPOTHESIS_PROFILE=dev uv run pytest`.

Pad ispisuje minimalni primjer (seed, `sort_dice`, indekse) i, preko `note`, stvarno
odigrane akcije te `@reproduce_failure` blob za ponavljanje.
"""

import os
from collections.abc import Callable

import numpy as np
import pytest
from hypothesis import settings

from yamb_env import scoring
from yamb_env.store import GameRecord

settings.register_profile("dev", max_examples=200, deadline=None, print_blob=True)
settings.register_profile("ci", settings.get_profile("dev"), derandomize=True, database=None)
settings.load_profile(os.environ.get("HYPOTHESIS_PROFILE", "ci" if os.environ.get("CI") else "dev"))


def _napravi_zapise(n: int, seed: int) -> list[GameRecord]:
    """`n` nasumičnih, ali valjanih partija s `game_index` 0 … n − 1 (isti `seed` = isti zapisi).

    Ploča ima bodove 0–80, `turns` je permutacija poteza 0–55, `rolls` su 1–3, a snimka ima
    150 akcija. `total` je zbroj stupaca iz `scoring.column_totals` (s bonusom), kao u pravoj
    partiji. Seed prve partije je 2**64 − 1, pa svaka serija ima i seed ≥ 2**63.
    """
    rng = np.random.default_rng(seed)
    zapisi = []
    for i in range(n):
        cells = rng.integers(0, 81, size=(4, 14)).astype(np.int16)
        turns = rng.permutation(56).reshape(4, 14).astype(np.int8)
        rolls = rng.integers(1, 4, size=(4, 14)).astype(np.int8)
        total = int(scoring.column_totals(cells)[:, 4].sum())

        if i == 0:
            seed_partije = 2**64 - 1
        else:
            seed_partije = int(rng.integers(0, 2**64, dtype=np.uint64))

        zapisi.append(
            GameRecord(
                game_index=i,
                seed=seed_partije,
                total=total,
                cells=cells,
                turns=turns,
                rolls=rolls,
                actions=rng.integers(0, 256, size=150, dtype=np.uint8).tobytes(),
            )
        )
    return zapisi


@pytest.fixture
def make_records() -> Callable[[int, int], list[GameRecord]]:
    """Tvornica testnih partija: `make_records(n, seed)` (EVAL-01-TEST, EVAL-04/05-TEST)."""
    return _napravi_zapise
