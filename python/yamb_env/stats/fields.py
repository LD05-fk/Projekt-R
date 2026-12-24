"""Statistika po poljima: toplinska mapa, bonus, srednji dio i uspješnost najava."""

from dataclasses import dataclass

import numpy as np
import polars as pl
from numpy.typing import NDArray

from yamb_env.constants import N_COLS, N_ROWS
from yamb_env.store import ResultStore

REDAK_JEDINICE = 0
REDAK_MAX = 6
REDAK_MIN = 7
PRAG_BONUSA = 60


@dataclass(frozen=True)
class FieldStats:
    """Prosjeci po polju i stupcu za jedan run."""

    mean_score: NDArray[np.float64]  # [4, 14]
    zero_rate: NDArray[np.float64]  # [4, 14]
    upper_bonus_rate: NDArray[np.float64]  # [4]
    announce_success_rate: float
    middle_mean: NDArray[np.float64]  # [4]


def field_stats(store: ResultStore, run_id: int) -> FieldStats:
    """Toplinska mapa i stope po stupcu za run `run_id`."""
    partije = store.game_totals([run_id])
    if partije.height == 0:
        raise ValueError(f"run {run_id} nema partija")

    # 1. Toplinska mapa. NaN ostaje ako nijedna partija runa nema spremljenu ploču.
    mean_score = np.full((N_COLS, N_ROWS), np.nan)
    zero_rate = np.full((N_COLS, N_ROWS), np.nan)
    for polje in store.cell_stats(run_id).iter_rows(named=True):
        mean_score[polje["col"], polje["row"]] = polje["mean_score"]
        zero_rate[polje["col"], polje["row"]] = polje["zero_rate"]

    # 2. Po partiji i stupcu: zbroj polja 1–6 te jedinice, max i min za srednji dio.
    bodovi = pl.col("score")
    redak = pl.col("row")
    po_partiji = (
        store.game_cells(run_id)
        .group_by(["game_id", "col"])
        .agg(
            bodovi.filter(redak < 6).sum().alias("gornji"),
            bodovi.filter(redak == REDAK_JEDINICE).sum().alias("jedinice"),
            bodovi.filter(redak == REDAK_MAX).sum().alias("max"),
            bodovi.filter(redak == REDAK_MIN).sum().alias("min"),
        )
    )

    # 3. Tek sad prosjek preko partija, za svaki stupac posebno.
    upper_bonus_rate = np.full(N_COLS, np.nan)
    middle_mean = np.full(N_COLS, np.nan)
    for col in range(N_COLS):
        stupac = po_partiji.filter(pl.col("col") == col)
        if stupac.height == 0:
            continue

        ima_bonus = stupac["gornji"].to_numpy() >= PRAG_BONUSA
        upper_bonus_rate[col] = ima_bonus.mean()

        razlika = stupac["max"].to_numpy() - stupac["min"].to_numpy()
        srednji_dio = razlika * stupac["jedinice"].to_numpy()
        middle_mean[col] = np.maximum(srednji_dio, 0).mean()

    # 4. Udio uspješnih od 14 najava; partije bez ploče imaju NULL i preskaču se.
    najave = partije["announce_success"].drop_nulls().to_numpy()
    if len(najave) > 0:
        announce_success_rate = float(najave.mean()) / N_ROWS
    else:
        announce_success_rate = float("nan")

    return FieldStats(mean_score, zero_rate, upper_bonus_rate, announce_success_rate, middle_mean)
