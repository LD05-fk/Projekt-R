"""Čitanje iz baze za dashboard, s cacheom koji se poništi kad se baza promijeni."""

import os
from pathlib import Path

import polars as pl
import streamlit as st

from yamb_env import stats
from yamb_env.store import ResultStore

ZADANA_PUTANJA = Path("results/yamb.db")
UCITAVANJE = "Učitavam podatke…"


def db_path() -> Path:
    """Putanja baze: `YAMB_DB` ako je postavljena (postavlja je `yamb dashboard`)."""
    return Path(os.environ.get("YAMB_DB") or ZADANA_PUTANJA)


def db_exists() -> bool:
    """Postoji li datoteka baze (bez stvaranja nove)."""
    return db_path().is_file()


def _vrijeme_izmjene(datoteka: Path) -> float:
    try:
        return datoteka.stat().st_mtime
    except FileNotFoundError:
        # Bez prethodne provjere postojanja: SQLite smije obrisati `-wal` u bilo kojem trenutku.
        return 0.0


def db_key() -> tuple[float, float]:
    """Ključ cachea: vrijeme izmjene baze i njezine `-wal` datoteke (0 ako ne postoji)."""
    baza = db_path()
    # U načinu WAL novi podaci prvo idu u `-wal`, a glavna datoteka ostaje ista.
    wal = baza.with_name(baza.name + "-wal")
    return _vrijeme_izmjene(baza), _vrijeme_izmjene(wal)


@st.cache_data(show_spinner=UCITAVANJE)
def load_players(key: tuple[float, float]) -> pl.DataFrame:
    """Svi igrači; `key` (iz `db_key`) postoji samo zato da se cache poništi."""
    with ResultStore(db_path()) as baza:
        return baza.players()


@st.cache_data(show_spinner=UCITAVANJE)
def load_runs(key: tuple[float, float], kind: str | None = None) -> pl.DataFrame:
    """Svi runovi (ili samo jedne vrste)."""
    with ResultStore(db_path()) as baza:
        return baza.runs(kind=kind)


@st.cache_data(show_spinner=UCITAVANJE)
def load_run_summary(key: tuple[float, float], run_ids: tuple[int, ...]) -> pl.DataFrame:
    """`stats.summary` za runove s barem jednom partijom (ostali bez prosjeka)."""
    with ResultStore(db_path()) as baza:
        runovi = baza.runs().filter(pl.col("games_done") > 0)
        s_partijama = set(runovi["run_id"])
        return stats.summary(baza, [r for r in run_ids if r in s_partijama])


@st.cache_data(show_spinner=UCITAVANJE)
def load_totals(key: tuple[float, float], run_ids: tuple[int, ...]) -> pl.DataFrame:
    """Partije odabranih runova, jedan redak po partiji (`ResultStore.game_totals`)."""
    with ResultStore(db_path()) as baza:
        return baza.game_totals(run_ids)


@st.cache_data(show_spinner=UCITAVANJE)
def load_progress(key: tuple[float, float], player_name: str) -> pl.DataFrame:
    """Napredak igrača, jedan redak po generaciji (`stats.progress`)."""
    with ResultStore(db_path()) as baza:
        return stats.progress(baza, player_name)


@st.cache_data(show_spinner=UCITAVANJE)
def load_baselines(key: tuple[float, float]) -> pl.DataFrame:
    """Referentni botovi (igrači bez generacije): `player_name, mean, run_id`."""
    with ResultStore(db_path()) as baza:
        # Samo solo evaluacije, kao u stats.progress: partije protiv drugih nisu usporedive.
        runovi = baza.runs(kind="eval").filter(
            pl.col("generation").is_null(),
            pl.col("status") == "finished",
            pl.col("num_players") == 1,
        )

        # runs() vraća najnovije prve, pa se za svakog igrača uzima prvi na koji naiđemo.
        zadnji_run: dict[str, int] = {}
        for run in runovi.iter_rows(named=True):
            if run["player_name"] not in zadnji_run:
                zadnji_run[run["player_name"]] = run["run_id"]

        prosjeci = stats.summary(baza, list(zadnji_run.values()))["mean"]
        return pl.DataFrame(
            {
                "player_name": list(zadnji_run),
                "mean": prosjeci,
                "run_id": list(zadnji_run.values()),
            },
            schema={"player_name": pl.String, "mean": pl.Float64, "run_id": pl.Int64},
        )


@st.cache_data(show_spinner=UCITAVANJE)
def load_field_stats(key: tuple[float, float], run_id: int) -> stats.FieldStats:
    """Statistika po poljima jednog runa (`stats.field_stats`).

    Run bez partija baca `ValueError`.
    """
    with ResultStore(db_path()) as baza:
        return stats.field_stats(baza, run_id)


@st.cache_data(show_spinner=UCITAVANJE)
def load_compare(key: tuple[float, float], run_a: int, run_b: int) -> stats.Comparison:
    """Usporedba runa B s runom A (`stats.compare`).

    Isti run ili run bez dovoljno partija baca `ValueError`.
    """
    with ResultStore(db_path()) as baza:
        return stats.compare(baza, run_a, run_b)
