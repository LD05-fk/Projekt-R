"""Statistika rezultata: sažetak, histogram, normalna krivulja, napredak, klizni prosjek."""

import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass

import numpy as np
import polars as pl
from numpy.typing import NDArray
from scipy import stats as sps

from yamb_env.store import ResultStore

STUPCI_SAZETKA = [
    "run_id",
    "n",
    "mean",
    "ci95_low",
    "ci95_high",
    "std",
    "median",
    "p10",
    "p90",
    "min",
    "max",
]
STUPCI_NAPRETKA = ["generation", "mean", "ci95_low", "ci95_high", "p10", "p90", "n"]


@dataclass(frozen=True)
class Histogram:
    """Histogram rezultata: rubovi razreda, broj partija i gustoća po razredu."""

    edges: NDArray[np.float64]
    counts: NDArray[np.int64]
    density: NDArray[np.float64]


@dataclass(frozen=True)
class NormalFit:
    """Normalna razdioba prilagođena rezultatima (za Gaussovu krivulju na dashboardu)."""

    mu: float
    sigma: float
    pdf: Callable[[NDArray[np.float64]], NDArray[np.float64]]


def summary(store: ResultStore, run_ids: Sequence[int]) -> pl.DataFrame:
    """Po runu: n, prosjek s 95 % CI, std, medijan, p10, p90, min, max."""
    redci = []
    for run_id in run_ids:
        # 1. Ukupni rezultati svih partija ovog runa.
        totals = store.game_totals([run_id])["total"].to_numpy()
        n = len(totals)
        if n == 0:
            raise ValueError(f"run {run_id} nema partija")

        # 2. Prosjek i 95 % interval pouzdanosti (Studentova t-razdioba).
        mean = float(totals.mean())
        if n > 1:
            std = float(totals.std(ddof=1))
            standardna_greska = std / math.sqrt(n)
            # 0.975 jer se 5 % dijeli na oba kraja: 2,5 % ispod i 2,5 % iznad.
            pola_sirine = float(sps.t.ppf(0.975, n - 1)) * standardna_greska
        else:
            # Iz jedne partije rasipanje se ne može procijeniti.
            std = math.nan
            pola_sirine = math.nan

        # 3. Percentili: ispod p10 je 10 % partija, iznad p90 je 10 % partija.
        p10, median, p90 = np.percentile(totals, [10, 50, 90], method="linear")

        # 4. Redak, istim redoslijedom kao STUPCI_SAZETKA.
        redci.append(
            (
                run_id,
                n,
                mean,
                mean - pola_sirine,
                mean + pola_sirine,
                std,
                float(median),
                float(p10),
                float(p90),
                int(totals.min()),
                int(totals.max()),
            )
        )

    return pl.DataFrame(redci, schema=STUPCI_SAZETKA, orient="row")


def score_histogram(totals: NDArray[np.int64], bin_width: int = 10) -> Histogram:
    """Histogram s razredima širine `bin_width`, poravnatima na višekratnik širine."""
    # 1. Rubovi na višekratnicima širine, npr. za širinu 10: 593 → 590 i 812 → 820.
    #    +1 jer desni rub ne pripada razredu: rezultat 820 mora dobiti razred [820, 830).
    prvi_rub = math.floor(totals.min() / bin_width) * bin_width
    zadnji_rub = math.ceil((totals.max() + 1) / bin_width) * bin_width
    broj_razreda = (zadnji_rub - prvi_rub) // bin_width
    edges = prvi_rub + bin_width * np.arange(broj_razreda + 1, dtype=np.float64)

    # 2. Broj partija u svakom razredu.
    counts, _ = np.histogram(totals, bins=edges)

    # 3. Gustoća: površina svih stupaca zajedno je 1.
    density = counts / (len(totals) * bin_width)

    return Histogram(edges, counts, density)


def normal_fit(totals: NDArray[np.int64]) -> NormalFit:
    """`mu` = prosjek, `sigma` = std (ddof=1), `pdf(x)` = gustoća normalne razdiobe."""
    mu = float(totals.mean())
    sigma = float(totals.std(ddof=1))

    def gustoca(x: NDArray[np.float64]) -> NDArray[np.float64]:
        """Visina Gaussove krivulje u točkama `x`."""
        return np.asarray(sps.norm.pdf(x, mu, sigma), dtype=np.float64)

    return NormalFit(mu, sigma, gustoca)


def rolling_mean(totals: NDArray[np.int64], window: int = 1000) -> NDArray[np.float64]:
    """Klizni prosjek istog oblika; prvih `window − 1` je prosjek dosadašnjih (bez NaN)."""
    # 1. Kumulativni zbroj, npr. [4, 2, 6, 8] → [4, 6, 12, 20].
    kumulativno = np.cumsum(totals, dtype=np.float64)

    # 2. Zbroj zadnjih `window`: od svega dosad oduzmi ono prije prozora.
    #    Za window = 2 na zadnjem mjestu: 20 − 6 = 14 = 6 + 8.
    zbrojevi = kumulativno.copy()
    zbrojevi[window:] = kumulativno[window:] - kumulativno[:-window]

    # 3. Koliko je partija u prozoru: 1, 2, 3, … i najviše `window`.
    dosad = np.arange(1, len(totals) + 1)
    u_prozoru = np.minimum(dosad, window)

    return zbrojevi / u_prozoru


def progress(store: ResultStore, player_name: str) -> pl.DataFrame:
    """Napredak po generaciji: zadnji završeni `eval` run svake generacije."""
    # 1. Samo završene solo evaluacije s poznatom generacijom.
    runs = store.runs(player_name=player_name, kind="eval").filter(
        pl.col("status") == "finished",
        pl.col("num_players") == 1,
        pl.col("generation").is_not_null(),
    )

    # 2. Zadnji run svake generacije: runs() vraća najnovije prve, pa se uzima prvi na koji naiđemo.
    run_po_generaciji: dict[int, int] = {}
    for run in runs.iter_rows(named=True):
        generacija = run["generation"]
        if generacija not in run_po_generaciji:
            run_po_generaciji[generacija] = run["run_id"]

    # 3. Sažetak svakog odabranog runa, od najmanje generacije prema najvećoj.
    redci = []
    for generacija in sorted(run_po_generaciji):
        sazetak = summary(store, [run_po_generaciji[generacija]]).row(0, named=True)
        redci.append(
            (
                generacija,
                sazetak["mean"],
                sazetak["ci95_low"],
                sazetak["ci95_high"],
                sazetak["p10"],
                sazetak["p90"],
                sazetak["n"],
            )
        )

    return pl.DataFrame(redci, schema=STUPCI_NAPRETKA, orient="row")
