"""Unit testovi modula `yamb_env.stats` (EVAL-04-BE): rubni slučajevi, presuda i rečenica.

Formule prema `numpy`/`scipy` i simulaciju provjeravaju `test_stats.py` i
`test_stats_power.py` (EVAL-04-TEST).
"""

import math
from pathlib import Path

import numpy as np
import pytest

from yamb_env.stats import compare, rolling_mean, score_histogram, summary
from yamb_env.stats.compare import _imena, _test_razlike, _text, _verdict
from yamb_env.store import GameRecord, ResultStore

GEN_9 = ("Generacija 9", "generacije 9")
GEN_10 = ("Generacija 10", "generacije 10")


def _run(store: ResultStore, indeksi: range, base_seed: int | None = 1, sort_dice: bool = True):
    """Run igrača `x` s partijama zadanih `game_index`; vraća id runa."""
    igrac = store.get_or_create_player("x", generation=None, kind="bot", spec="x")
    run = store.start_run(
        igrac, kind="eval", base_seed=base_seed, games_requested=None, sort_dice=sort_dice
    )
    partije = []
    for i in indeksi:
        # Kvadrat da razlike dvaju runova ne budu sve jednake.
        partije.append(GameRecord(game_index=i, seed=i, total=100 + run * i * i))
    store.add_games(run, partije)
    return run


@pytest.mark.parametrize(
    ("totals", "sirina", "rubovi", "brojevi"),
    [
        ([0, 5, 10, 19, 20], 10, [0, 10, 20, 30], [2, 2, 1]),
        ([593, 599], 10, [590, 600], [2]),
        ([3, 5], 1, [3, 4, 5, 6], [1, 0, 1]),
    ],
)
def test_rubovi_histograma(
    totals: list[int], sirina: int, rubovi: list[int], brojevi: list[int]
) -> None:
    h = score_histogram(np.array(totals), bin_width=sirina)

    assert h.edges.tolist() == rubovi
    assert h.counts.tolist() == brojevi
    assert (h.density * sirina).sum() == pytest.approx(1)


@pytest.mark.parametrize(
    ("window", "ocekivano"),
    [(3, [0, 0.5, 1, 2, 3]), (5, [0, 0.5, 1, 1.5, 2]), (1000, [0, 0.5, 1, 1.5, 2])],
)
def test_klizni_prosjek(window: int, ocekivano: list[float]) -> None:
    assert rolling_mean(np.arange(5), window).tolist() == ocekivano


def test_sazetak_jedne_partije_nema_interval(tmp_path: Path) -> None:
    with ResultStore(tmp_path / "b.db") as store:
        redak = summary(store, [_run(store, range(1))]).row(0, named=True)

    assert redak["mean"] == 100
    assert math.isnan(redak["std"])
    assert math.isnan(redak["ci95_low"])


@pytest.mark.parametrize(
    ("ci", "presuda"),
    [
        ((0.5, 3.0), "bolja"),
        ((-3.0, -0.5), "lošija"),
        ((-1.0, 2.0), "nije dokazano"),
        ((0.0, 2.0), "nije dokazano"),
        ((-2.0, 0.0), "nije dokazano"),
    ],
)
def test_presuda_iz_intervala(ci: tuple[float, float], presuda: str) -> None:
    assert _verdict(ci) == presuda


def test_recenica_bolja() -> None:
    tekst = _text(GEN_9, GEN_10, "bolja", 12.4, (8.1, 16.7), "paired", 0.0003, 0.05)
    assert tekst == (
        "Generacija 10 je bolja od generacije 9: "
        "+12,4 boda (95 % CI 8,1 do 16,7; upareni t-test, p = 0,0003)."
    )


def test_recenica_losija_i_vrlo_mali_p() -> None:
    tekst = _text(GEN_9, GEN_10, "lošija", -3.0, (-4.2, -1.8), "welch", 0.00002, 0.05)
    assert tekst == (
        "Generacija 10 je lošija od generacije 9: "
        "−3,0 boda (95 % CI −4,2 do −1,8; Welchov t-test, p < 0,0001)."
    )


def test_recenica_nije_dokazano_i_druga_razina() -> None:
    tekst = _text(GEN_9, GEN_10, "nije dokazano", 1.2, (-2.3, 4.7), "welch", 0.412, 0.01)
    assert tekst == (
        "Razlika između generacije 9 i generacije 10 nije dokazana: "
        "+1,2 boda (99 % CI −2,3 do 4,7; Welchov t-test, p = 0,4120)."
    )


def test_ime_bez_generacije() -> None:
    ime = _imena({"generation": None, "player_name": "greedy", "run_id": 3})
    assert ime == ("greedy (run 3)", "greedy (run 3)")


@pytest.mark.parametrize(
    ("indeksi", "base_seed", "sort_dice", "test", "n_b"),
    [
        (range(2, 9), 1, True, "paired", 3),  # zajednički su samo indeksi 2, 3 i 4
        (range(4, 9), 1, True, "welch", 5),  # jedan zajednički indeks nije dovoljan
        (range(5), 2, True, "welch", 5),
        (range(5), None, True, "welch", 5),
        (range(5), 1, False, "welch", 5),
    ],
)
def test_odabir_testa(
    tmp_path: Path, indeksi: range, base_seed: int | None, sort_dice: bool, test: str, n_b: int
) -> None:
    with ResultStore(tmp_path / "b.db") as store:
        a = _run(store, range(5))
        b = _run(store, indeksi, base_seed, sort_dice)
        c = compare(store, a, b)

    assert c.test == test
    assert c.n_b == n_b
    assert c.diff == pytest.approx(c.mean_b - c.mean_a)


def test_razlicita_pravila_se_ne_uparuju(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    with ResultStore(tmp_path / "b.db") as store:
        a = _run(store, range(5))
        monkeypatch.setattr("yamb_env.store.store._core.RULES_VERSION", "druga")
        b = _run(store, range(5))
        assert compare(store, a, b).test == "welch"


@pytest.mark.parametrize("paired", [True, False])
def test_bez_rasipanja_interval_je_sama_razlika(paired: bool) -> None:
    a = np.array([5, 5, 5])

    razlika, ci, _, p = _test_razlike(a, a + 2, paired=paired, alpha=0.05)
    assert (razlika, ci, p) == (2, (2, 2), 0)

    razlika, ci, _, p = _test_razlike(a, a, paired=paired, alpha=0.05)
    assert (razlika, ci, p) == (0, (0, 0), 1)
