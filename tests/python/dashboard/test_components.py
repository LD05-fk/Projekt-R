"""Čiste funkcije dashboarda: oznake, boje, brojevi, graf distribucije i ključ cachea."""

import math
import os
from pathlib import Path

import numpy as np
import polars as pl
import pytest

from yamb_env import stats
from yamb_env.dashboard import components, data


@pytest.mark.parametrize(
    ("generacija", "ocekivano"),
    [(3, "greedy g3 · run 12"), (0, "greedy g0 · run 12"), (None, "greedy · run 12")],
)
def test_run_label(generacija: int | None, ocekivano: str) -> None:
    run = {"player_name": "greedy", "generation": generacija, "run_id": 12}
    assert components.run_label(run) == ocekivano


@pytest.mark.parametrize(
    ("broj", "decimala", "ocekivano"),
    [
        (612.345, 1, "612,3"),
        (24000, 0, "24\u00a0000"),
        (1234567.89, 2, "1\u00a0234\u00a0567,89"),
        (-30.66, 1, "-30,7"),
        (0, 1, "0,0"),
        (math.nan, 1, "—"),
    ],
)
def test_fmt(broj: float, decimala: int, ocekivano: str) -> None:
    assert components.fmt(broj, decimala) == ocekivano


def test_run_colors_dodjeljuje_boje_redom_odabira() -> None:
    boje = components.run_colors([12, 5])
    assert boje == {12: components.BOJE_SVIJETLE[0], 5: components.BOJE_SVIJETLE[1]}
    assert components.run_colors([12], tamna=True) == {12: components.BOJE_TAMNE[0]}


@pytest.mark.parametrize("tamna", [False, True])
def test_run_colors_osam_runova_ima_razlicite_boje_pa_se_ponavljaju(tamna: bool) -> None:
    boje = components.run_colors(range(9), tamna=tamna)
    assert len({boje[i] for i in range(8)}) == 8
    assert boje[8] == boje[0]


@pytest.mark.parametrize(
    ("broj_runova", "krivulja", "tragovi"),
    [
        (2, True, ["bar", "bar", "scatter", "scatter"]),
        (2, False, ["bar", "bar"]),
        # Više od 3 runa: samo obrisi, i kad je krivulja uključena.
        (4, True, ["scatter"] * 4),
    ],
)
def test_distribution_figure_tragovi_i_gustoca(
    broj_runova: int, krivulja: bool, tragovi: list[str]
) -> None:
    rng = np.random.default_rng(0)
    totali = {i: rng.normal(600, 40, 1000).astype(np.int64) for i in range(1, broj_runova + 1)}
    oznake = {i: f"greedy · run {i}" for i in totali}

    graf = components.distribution_figure(
        totali, oznake, components.run_colors(list(totali)), krivulja
    )

    assert [trag.type for trag in graf.data] == tragovi
    razred = 10 if tragovi[0] == "bar" else 20
    for trag, (run_id, rezultati) in zip(graf.data, totali.items(), strict=False):
        assert trag.name == oznake[run_id]
        np.testing.assert_array_equal(trag.y, stats.score_histogram(rezultati, razred).density)


def test_distribution_figure_bez_rasprsenosti_nema_krivulju() -> None:
    # Jedna partija nema standardnu devijaciju, pa bi krivulja bila sama NaN.
    graf = components.distribution_figure({1: np.array([455])}, {1: "a"}, {1: "#257de0"}, True)
    assert [trag.type for trag in graf.data] == ["bar"]


def test_progress_figure_pojasevi_prosjek_i_botovi() -> None:
    napredak = pl.DataFrame(
        {
            "generation": [1, 2, 4],
            "mean": [200.0, 250.0, 300.0],
            "ci95_low": [198.0, 247.0, 296.0],
            "ci95_high": [202.0, 253.0, 304.0],
            "p10": [120.0, 160.0, 210.0],
            "p90": [280.0, 340.0, 390.0],
            "n": [2000, 2000, 2000],
        }
    )
    botovi = pl.DataFrame({"player_name": ["greedy"], "mean": [600.0], "run_id": [12]})

    graf = components.progress_figure(napredak, None, "#257de0")
    # Dva pojasa po dvije granice, pa prosjek povrh njih.
    stupci = ["p90", "p10", "ci95_high", "ci95_low", "mean"]
    assert [list(trag.y) for trag in graf.data] == [napredak[s].to_list() for s in stupci]
    assert all(list(trag.x) == [1, 2, 4] for trag in graf.data)
    assert len(graf.layout.shapes) == 0

    s_botom = components.progress_figure(napredak, botovi, "#257de0")
    assert len(s_botom.data) == 5
    assert [crta.y0 for crta in s_botom.layout.shapes] == [600.0]
    assert s_botom.layout.annotations[0].text == "greedy 600,0"
    # Bot je bolji od svih generacija, a crta mu ipak mora stati na graf.
    assert s_botom.layout.yaxis.range[1] > 600

    jedna = components.progress_figure(napredak.head(1), None, "#257de0")
    assert len(jedna.data) == 1
    assert list(jedna.data[0].error_y.array) == [2.0]


def test_board_heatmap_raspored_ploce() -> None:
    # Svako polje ima svoju vrijednost, pa bi se zamjena redaka i stupaca vidjela.
    bodovi = np.arange(56, dtype=np.float64).reshape(4, 14)
    graf = components.board_heatmap(bodovi, bodovi / 100, mode="zero", n=10_000)

    mapa = graf.data[0]
    assert mapa.z.shape == (14, 4)
    assert mapa.y[0] == "1"
    assert mapa.y[13] == "yamb"
    assert list(mapa.x) == ["dolje ↓", "gore ↑", "slobodna", "najava"]
    assert graf.layout.yaxis.autorange == "reversed"

    # Stupac „gore” (1), redak „tris” (9): 1 · 14 + 9 = 23.
    assert mapa.z[9, 1] == 0.23
    assert mapa.text[9][1] == "23\u00a0%"
    assert mapa.hovertext[9][1] == (
        "gore ↑ · tris<br>23,0 boda, 23\u00a0% nula<br>(n = 10\u00a0000)"
    )


def test_board_heatmap_sive_celije() -> None:
    bodovi = np.full((4, 14), 5.0)
    bodovi[2, 13] = np.nan
    mapa, sivo = components.board_heatmap(bodovi, bodovi / 100, mode="mean", n=1).data

    # Max, min i polje bez podatka crta samo sivi sloj, a tekst je uvijek u točno jednom.
    ocekivano = np.zeros((14, 4), dtype=bool)
    ocekivano[[6, 7]] = True
    ocekivano[13, 2] = True
    np.testing.assert_array_equal(np.isnan(mapa.z), ocekivano)
    np.testing.assert_array_equal(np.isnan(sivo.z), ~ocekivano)
    np.testing.assert_array_equal(mapa.text == "", ocekivano)
    np.testing.assert_array_equal(sivo.text == "", ~ocekivano)
    assert sivo.text[13][2] == "—"


@pytest.mark.parametrize(("najveci", "zmax"), [(10.0, 45.0), (60.0, 60.0)])
def test_board_heatmap_raspon_boja(najveci: float, zmax: float) -> None:
    bodovi = np.zeros((4, 14))
    bodovi[0, 13] = najveci
    graf = components.board_heatmap(bodovi, bodovi / 100, mode="mean", n=1)
    assert graf.data[0].zmax == zmax


def test_db_key_bez_datoteka(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("YAMB_DB", str(tmp_path / "nema.db"))
    assert not data.db_exists()
    assert data.db_key() == (0.0, 0.0)
    assert list(tmp_path.iterdir()) == []


def test_db_key_prati_bazu_i_wal(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    baza = tmp_path / "yamb.db"
    baza.touch()
    os.utime(baza, (100, 100))
    monkeypatch.setenv("YAMB_DB", str(baza))
    assert data.db_exists()
    assert data.db_key() == (100.0, 0.0)

    # SQLite u načinu WAL piše ovamo, a glavna datoteka ostaje ista.
    wal = tmp_path / "yamb.db-wal"
    wal.touch()
    os.utime(wal, (130, 130))
    assert data.db_key() == (100.0, 130.0)


def test_db_path_bez_varijable(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("YAMB_DB", raising=False)
    assert data.db_path() == Path("results/yamb.db")
