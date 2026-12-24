"""Usporedba dvaju runova: upareni t-test na istim seedovima, inače Welch, 95 % CI razlike (D61)."""

import math
from dataclasses import dataclass
from typing import Any, Literal

import numpy as np
import polars as pl
from numpy.typing import NDArray
from scipy import stats as sps

from yamb_env.store import ResultStore


@dataclass(frozen=True)
class Comparison:
    """Rezultat usporedbe runa B s runom A (`diff = mean_b − mean_a`)."""

    mean_a: float
    mean_b: float
    diff: float
    diff_ci95: tuple[float, float]
    test: Literal["paired", "welch"]
    t: float
    p: float
    n_a: int
    n_b: int
    verdict: Literal["bolja", "lošija", "nije dokazano"]
    text: str


def _test_razlike(
    a: NDArray[np.int64], b: NDArray[np.int64], *, paired: bool, alpha: float
) -> tuple[float, tuple[float, float], float, float]:
    """Razlika prosjeka `b − a`, njezin CI (razina `1 − alpha`), t i p; bez baze."""
    # 1. Razlika, njezina standardna greška i stupnjevi slobode (df) za t-razdiobu.
    if paired:
        # a[i] i b[i] su ista partija, pa se gleda samo razlika unutar svakog para.
        d = b - a
        razlika = float(d.mean())
        standardna_greska = float(d.std(ddof=1)) / math.sqrt(len(d))
        df = float(len(d) - 1)
    else:
        # Dva nezavisna uzorka: greške obaju prosjeka se zbrajaju (Welch).
        greska_a = float(a.var(ddof=1)) / len(a)
        greska_b = float(b.var(ddof=1)) / len(b)
        razlika = float(b.mean() - a.mean())
        standardna_greska = math.sqrt(greska_a + greska_b)
        # Welch–Satterthwaite; bez rasipanja je nazivnik 0, a taj slučaj rješava korak 2.
        df = math.nan
        if standardna_greska > 0:
            nazivnik = greska_a**2 / (len(a) - 1) + greska_b**2 / (len(b) - 1)
            df = (greska_a + greska_b) ** 2 / nazivnik

    # 2. Bez ikakvog rasipanja t nije definiran, a CI je sama razlika.
    if standardna_greska == 0:
        if razlika != 0:
            p = 0.0
        else:
            p = 1.0
        return razlika, (razlika, razlika), math.nan, p

    # 3. Interval oko razlike; alpha se dijeli na oba kraja.
    pola_sirine = float(sps.t.ppf(1 - alpha / 2, df)) * standardna_greska
    ci = (razlika - pola_sirine, razlika + pola_sirine)

    # 4. t i p-vrijednost; redoslijed (b, a) daje isti predznak kao razlika.
    if paired:
        rezultat = sps.ttest_rel(b, a)
    else:
        rezultat = sps.ttest_ind(b, a, equal_var=False)

    return razlika, ci, float(rezultat.statistic), float(rezultat.pvalue)


def _verdict(ci: tuple[float, float]) -> Literal["bolja", "lošija", "nije dokazano"]:
    """Presuda samo iz CI-ja razlike (D61); p-vrijednost ne odlučuje."""
    donja, gornja = ci
    if donja > 0:
        return "bolja"
    if gornja < 0:
        return "lošija"
    # CI sadrži ili dodiruje 0.
    return "nije dokazano"


def compare(store: ResultStore, run_a: int, run_b: int, alpha: float = 0.05) -> Comparison:
    """Je li run B bolji ili lošiji od runa A (presuda iz CI-ja razlike)."""
    if run_a == run_b:
        raise ValueError(f"run {run_a} se ne može usporediti sam sa sobom")

    # 1. Partije oba runa.
    partije_a = store.game_totals([run_a])
    partije_b = store.game_totals([run_b])
    for run_id, partije in ((run_a, partije_a), (run_b, partije_b)):
        if partije.height == 0:
            raise ValueError(f"run {run_id} nema partija")
        if partije.height < 2:
            raise ValueError(f"run {run_id} ima samo jednu partiju, a za usporedbu trebaju 2")

    # 2. Podaci o runovima: jesu li partije igrane na istim seedovima i pod istim pravilima.
    runs = store.runs()
    redak_a = runs.row(by_predicate=pl.col("run_id") == run_a, named=True)
    redak_b = runs.row(by_predicate=pl.col("run_id") == run_b, named=True)
    paired = (
        redak_a["base_seed"] is not None
        and redak_a["base_seed"] == redak_b["base_seed"]
        and redak_a["rules_version"] == redak_b["rules_version"]
        and redak_a["sort_dice"] == redak_b["sort_dice"]
    )

    # 3. Isti base_seed i isti game_index = ista partija; par čine samo zajednički indeksi.
    parovi = partije_a.join(partije_b, on="game_index", suffix="_b")
    if parovi.height < 2:
        paired = False

    test: Literal["paired", "welch"]
    if paired:
        test = "paired"
        a = parovi["total"].to_numpy()
        b = parovi["total_b"].to_numpy()
    else:
        test = "welch"
        a = partije_a["total"].to_numpy()
        b = partije_b["total"].to_numpy()

    # 4. Razlika, njezin CI i presuda.
    diff, diff_ci95, t, p = _test_razlike(a, b, paired=paired, alpha=alpha)
    verdict = _verdict(diff_ci95)
    text = _text(_imena(redak_a), _imena(redak_b), verdict, diff, diff_ci95, test, p, alpha)

    return Comparison(
        mean_a=float(a.mean()),
        mean_b=float(b.mean()),
        diff=diff,
        diff_ci95=diff_ci95,
        test=test,
        t=t,
        p=p,
        n_a=len(a),
        n_b=len(b),
        verdict=verdict,
        text=text,
    )


def _broj(x: float, predznak: bool = False) -> str:
    """Broj na 1 decimalu s decimalnim zarezom i pravim minusom, npr. 12.4 → „12,4”."""
    zaokruzeno = round(x, 1)
    tekst = f"{abs(zaokruzeno):.1f}".replace(".", ",")
    if zaokruzeno < 0:
        return "−" + tekst
    if predznak:
        return "+" + tekst
    return tekst


def _imena(redak: dict[str, Any]) -> tuple[str, str]:
    """Ime runa u nominativu i genitivu, npr. („Generacija 9”, „generacije 9”)."""
    generacija = redak["generation"]
    if generacija is not None:
        return f"Generacija {generacija}", f"generacije {generacija}"

    ime = f"{redak['player_name']} (run {redak['run_id']})"
    return ime, ime


def _text(
    imena_a: tuple[str, str],
    imena_b: tuple[str, str],
    verdict: str,
    diff: float,
    ci: tuple[float, float],
    test: str,
    p: float,
    alpha: float,
) -> str:
    """Rečenica na hrvatskom, npr. „Generacija 10 je bolja od generacije 9: +12,4 boda (…).”"""
    _, genitiv_a = imena_a
    nominativ_b, genitiv_b = imena_b

    # 1. Dijelovi zagrade: razina CI-ja, naziv testa i p-vrijednost.
    razina = f"{(1 - alpha) * 100:g}".replace(".", ",")

    if test == "paired":
        naziv_testa = "upareni t-test"
    else:
        naziv_testa = "Welchov t-test"

    # Vrlo mali p bi se zaokružio na 0,0000, kao da je slučajnost nemoguća.
    if p < 0.0001:
        p_tekst = "p < 0,0001"
    else:
        p_tekst = f"p = {p:.4f}".replace(".", ",")

    razlika = _broj(diff, predznak=True)
    donja = _broj(ci[0])
    gornja = _broj(ci[1])
    detalji = f"{razlika} boda ({razina} % CI {donja} do {gornja}; {naziv_testa}, {p_tekst})"

    # 2. Rečenica prema presudi.
    if verdict == "nije dokazano":
        return f"Razlika između {genitiv_a} i {genitiv_b} nije dokazana: {detalji}."
    return f"{nominativ_b} je {verdict} od {genitiv_a}: {detalji}."
