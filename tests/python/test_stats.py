"""Testovi `yamb_env.stats` prema referentnim vrijednostima (EVAL-04-TEST).

Podaci poznate razdiobe upisuju se u pravu bazu, a rezultat se uspoređuje s `numpy` i `scipy`.
Rubovi histograma, klizni prosjek, presuda i točne rečenice su u `test_stats_unit.py`.
"""

import re
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import pytest
from numpy.typing import NDArray
from scipy import stats as sps
from typer.testing import CliRunner

from yamb_env.cli import app
from yamb_env.stats import compare, field_stats, normal_fit, progress, summary
from yamb_env.store import GameRecord, ResultStore

N = 10_000


@pytest.fixture
def store(tmp_path: Path):
    with ResultStore(tmp_path / "stats.db") as s:
        yield s


def _normalna(seed: int, n: int = N, mu: float = 600, sigma: float = 40) -> NDArray[np.int64]:
    """`n` cijelih rezultata iz normalne razdiobe."""
    rng = np.random.default_rng(seed)
    return np.rint(rng.normal(mu, sigma, n)).astype(np.int64)


def _spremi(
    store: ResultStore,
    totals: Sequence[int] | NDArray[np.int64],
    generation: int = 1,
    base_seed: int | None = 1,
    status: str = "finished",
    num_players: int = 1,
) -> int:
    """Run igrača `fake` sa zadanim rezultatima; vraća id runa."""
    igrac = store.get_or_create_player("fake", generation=generation, kind="agent", spec="fake")
    run = store.start_run(
        igrac,
        kind="eval",
        base_seed=base_seed,
        games_requested=len(totals),
        sort_dice=True,
        num_players=num_players,
    )
    partije = []
    for i, total in enumerate(totals):
        partije.append(GameRecord(game_index=i, seed=i, total=int(total)))
    store.add_games(run, partije)
    store.finish_run(run, status)
    return run


def _spremi_ploce(store: ResultStore, ploce: list[NDArray[np.int16] | None]) -> int:
    """Run s jednom partijom po ploči; None je partija bez spremljene ploče."""
    igrac = store.get_or_create_player("ploce", generation=None, kind="bot", spec="ploce")
    run = store.start_run(
        igrac, kind="eval", base_seed=1, games_requested=len(ploce), sort_dice=True
    )
    partije = []
    for i, ploca in enumerate(ploce):
        partije.append(GameRecord(game_index=i, seed=i, total=0, cells=ploca))
    store.add_games(run, partije)
    return run


def test_sazetak_jednak_numpy_i_scipy(store: ResultStore) -> None:
    x = _normalna(1)
    drugi = _spremi(store, [1, 2, 3])
    run = _spremi(store, x)

    tablica = summary(store, [run, drugi])
    assert tablica["run_id"].to_list() == [run, drugi]
    redak = tablica.row(0, named=True)

    assert redak["n"] == N
    assert redak["mean"] == pytest.approx(np.mean(x), rel=1e-9)
    assert redak["std"] == pytest.approx(np.std(x, ddof=1), rel=1e-9)
    assert redak["median"] == np.median(x)
    assert redak["p10"] == pytest.approx(np.percentile(x, 10))
    assert redak["p90"] == pytest.approx(np.percentile(x, 90))
    assert (redak["min"], redak["max"]) == (x.min(), x.max())
    ci = sps.t.interval(0.95, N - 1, np.mean(x), sps.sem(x))
    assert (redak["ci95_low"], redak["ci95_high"]) == pytest.approx(ci, rel=1e-9)


def test_normalna_krivulja() -> None:
    f = normal_fit(_normalna(1))

    assert f.mu == pytest.approx(600, rel=0.01)
    assert f.sigma == pytest.approx(40, rel=0.01)
    x = np.array([560.0, 600.0])
    assert f.pdf(x) == pytest.approx(sps.norm.pdf(x, f.mu, f.sigma))


def test_upareni_test_jednak_scipyju(store: ResultStore) -> None:
    a = _normalna(1)
    b = a + 10 + _normalna(2, mu=0, sigma=15)
    run_a = _spremi(store, a, generation=1)
    run_b = _spremi(store, b, generation=2)

    c = compare(store, run_a, run_b)

    referenca = sps.ttest_rel(b, a)
    ci = referenca.confidence_interval(0.95)
    assert (c.test, c.n_a, c.n_b) == ("paired", N, N)
    assert abs(c.diff - 10) < 1
    assert c.diff_ci95 == pytest.approx((ci.low, ci.high), rel=1e-9)
    assert (c.t, c.p) == pytest.approx((referenca.statistic, referenca.pvalue), rel=1e-9)
    assert c.verdict == "bolja"
    assert c.text.startswith("Generacija 2 je bolja od generacije 1: +")
    assert "upareni t-test" in c.text

    # Zamjena redoslijeda okreće predznak i presudu.
    obrnuto = compare(store, run_b, run_a)
    assert obrnuto.diff == -c.diff
    assert obrnuto.verdict == "lošija"


def test_welch_jednak_scipyju(store: ResultStore) -> None:
    a = _normalna(1)
    b = _normalna(2, n=8_000, mu=610, sigma=60)
    run_a = _spremi(store, a, generation=1, base_seed=1)
    run_b = _spremi(store, b, generation=2, base_seed=2)

    c = compare(store, run_a, run_b, alpha=0.01)

    referenca = sps.ttest_ind(b, a, equal_var=False)
    ci = referenca.confidence_interval(0.99)
    assert (c.test, c.n_a, c.n_b) == ("welch", N, 8_000)
    assert 8 < c.diff < 12
    assert c.diff_ci95 == pytest.approx((ci.low, ci.high), rel=1e-9)
    assert (c.t, c.p) == pytest.approx((referenca.statistic, referenca.pvalue), rel=1e-9)
    assert c.verdict == "bolja"
    assert "Welchov t-test" in c.text


def test_uparivanje_vidi_razliku_koju_welch_ne_vidi(store: ResultStore) -> None:
    a = _normalna(1, n=2_000)
    b = a + 2 + _normalna(2, n=2_000, mu=0, sigma=15)
    run_a = _spremi(store, a, generation=1, base_seed=1)
    isti_seed = _spremi(store, b, generation=2, base_seed=1)
    drugi_seed = _spremi(store, b, generation=2, base_seed=2)

    assert compare(store, run_a, isti_seed).verdict == "bolja"
    assert compare(store, run_a, drugi_seed).verdict == "nije dokazano"


def test_napredak_uzima_zadnji_zavrsen_solo_run(store: ResultStore) -> None:
    for generacija in (3, 1, 2):
        _spremi(store, [0, 2], generation=generacija)
        _spremi(store, [100 * generacija, 100 * generacija + 2], generation=generacija)
    # Noviji, ali ne ulaze: prekinut run i run s više igrača.
    _spremi(store, [900, 902], generation=2, status="failed")
    _spremi(store, [900, 902], generation=3, num_players=3)

    tablica = progress(store, "fake")

    assert tablica["generation"].to_list() == [1, 2, 3]
    assert tablica["mean"].to_list() == [101, 201, 301]
    assert tablica["n"].to_list() == [2, 2, 2]

    prazna = progress(store, "nepoznat")
    assert prazna.height == 0
    assert prazna.columns == tablica.columns


def test_polja_po_stupcu(store: ResultStore) -> None:
    ploce: list[NDArray[np.int16] | None] = []
    for gornji_zbroj in (63, 60, 59, 0):
        ploca = np.zeros((4, 14), dtype=np.int16)
        ploca[0, 5] = gornji_zbroj
        ploca[1, 0] = 3
        ploca[1, 6] = 28
        ploca[1, 7] = 8
        ploca[2, 0] = 1
        ploca[2, 7] = 20  # max < min: srednji dio je 0, a ne −20
        ploca[3, :7] = 1  # 7 od 14 najava uspješno
        ploce.append(ploca)
    # Dvije partije bez ploče ne smiju pokvariti nijednu stopu.
    f = field_stats(store, _spremi_ploce(store, [*ploce, None, None]))

    assert f.mean_score.shape == (4, 14)
    assert f.mean_score[1, 0] == 3
    assert f.zero_rate[1, 0] == 0
    assert f.zero_rate[1, 5] == 1
    assert f.zero_rate[0, 5] == 0.25
    assert f.upper_bonus_rate.tolist() == [0.5, 0, 0, 0]
    assert f.middle_mean[:3].tolist() == [0, 60, 0]
    assert f.announce_success_rate == 0.5


def test_run_bez_partija_i_usporedba_sa_sobom(store: ResultStore) -> None:
    pun = _spremi(store, [1, 2])
    prazan = _spremi(store, [])

    with pytest.raises(ValueError, match=f"run {prazan} nema partija"):
        summary(store, [prazan])
    with pytest.raises(ValueError, match=f"run {prazan} nema partija"):
        compare(store, pun, prazan)
    with pytest.raises(ValueError, match=f"run {prazan} nema partija"):
        field_stats(store, prazan)
    with pytest.raises(ValueError, match="sam sa sobom"):
        compare(store, pun, pun)


def test_prosjek_jednak_ispisu_yamb_eval(tmp_path: Path) -> None:
    baza = tmp_path / "eval.db"
    runner = CliRunner(env={"NO_COLOR": "1", "COLUMNS": "120"})
    rezultat = runner.invoke(app, ["eval", "greedy", "--games", "500", "--db", str(baza)])
    assert rezultat.exit_code == 0, rezultat.output

    nadeno = re.search(r"prosjek \(95 % CI\)\D*([\d,]+) ± ([\d,]+)", rezultat.output)
    assert nadeno is not None, rezultat.output

    with ResultStore(baza) as s:
        redak = summary(s, [1]).row(0, named=True)
    pola = redak["ci95_high"] - redak["mean"]
    assert nadeno.group(1) == f"{redak['mean']:.1f}".replace(".", ",")
    assert nadeno.group(2) == f"{pola:.1f}".replace(".", ",")
