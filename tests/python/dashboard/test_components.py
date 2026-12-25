"""Čiste funkcije dashboarda: oznake, boje, brojevi i ključ cachea (DASH-01-FE)."""

import math
import os
from pathlib import Path

import pytest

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
