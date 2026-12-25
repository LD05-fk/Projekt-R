"""Ulazna točka dashboarda: postavke stranice, bočna traka s odabirom i navigacija."""

import shlex
from pathlib import Path
from typing import Any

import polars as pl
import streamlit as st

from yamb_env.dashboard import components, data
from yamb_env.errors import StoreError

LOGO = Path(__file__).parent / "static" / "logo.svg"
KOCKICA = Path(__file__).parent / "static" / "kockica.svg"
# Odabir iz bočne trake djeluje samo na ovim stranicama (skica DASH-01-DES).
STRANICE_S_ODABIROM = ("Pregled", "Distribucija")
KLJUCEVI_ODABIRA = ("sel_players", "sel_generations", "show_unfinished", "sel_run_ids")


def prazna_baza(razlog: str) -> None:
    """Poruka kad nema što prikazati: koja je baza otvorena i kako je napuniti."""
    putanja = data.db_path()
    # Bez `--db` bi `yamb eval` pisao u zadanu bazu, a ne u ovu.
    naredba = f"yamb eval random --db {shlex.quote(str(putanja))}"
    components.empty_state(
        f"Baza `{putanja}` {razlog}. Napuni je ovom naredbom pa osvježi stranicu:"
        f"\n\n```bash\n{naredba}\n```"
    )


def sacuvaj_odabir() -> None:
    """Zadrži odabir i na stranicama na kojima se bočni odabir ne crta."""
    # Streamlit briše vrijednost elementa koji se u izvođenju ne nacrta; ponovni upis je zadrži.
    for kljuc in KLJUCEVI_ODABIRA:
        if kljuc in st.session_state:
            st.session_state[kljuc] = st.session_state[kljuc]


def visestruki_odabir(naziv: str, kljuc: str, opcije: list[Any], **postavke: Any) -> list[Any]:
    """`st.multiselect` koji prvo izbaci odabrane vrijednosti kojih više nema u ponudi."""
    if kljuc in st.session_state:
        st.session_state[kljuc] = [v for v in st.session_state[kljuc] if v in opcije]
    odabrano: list[Any] = st.multiselect(naziv, opcije, key=kljuc, **postavke)
    return odabrano


def bocna_traka(runovi: pl.DataFrame) -> None:
    """Odabir igrača, generacija i evaluacija; vrijednosti ostaju u `st.session_state`."""
    # Svaki odabir sužava ponudu idućeg; prazan odabir znači „bez ograničenja”.
    igraci = visestruki_odabir(
        "Igrači",
        "sel_players",
        sorted(runovi["player_name"].unique()),
        placeholder="Svi igrači",
    )
    if igraci:
        runovi = runovi.filter(pl.col("player_name").is_in(igraci))

    generacije = visestruki_odabir(
        "Generacije",
        "sel_generations",
        sorted(runovi["generation"].drop_nulls().unique()),
        placeholder="Sve generacije",
    )
    if generacije:
        runovi = runovi.filter(pl.col("generation").is_in(generacije))

    # Kvačica je na ekranu ispod „Evaluacija”, a vrijednost joj treba već ovdje.
    if not st.session_state.get("show_unfinished", False):
        runovi = runovi.filter(pl.col("status") == "finished")

    oznake = {r["run_id"]: components.run_label(r) for r in runovi.iter_rows(named=True)}
    visestruki_odabir(
        "Evaluacije",
        "sel_run_ids",
        list(oznake),
        format_func=lambda run_id: oznake.get(run_id, str(run_id)),
        placeholder="Sve evaluacije",
    )
    st.checkbox("Prikaži i nedovršene", key="show_unfinished")


def main() -> None:
    """Postavke, prazno stanje, bočna traka i navigacija između stranica."""
    st.set_page_config(page_title="Yamb – rezultati", page_icon=str(KOCKICA), layout="wide")
    st.logo(str(LOGO), size="large", icon_image=str(KOCKICA))

    # Provjera ide prije ResultStorea, koji bi sam stvorio praznu bazu.
    if not data.db_exists():
        prazna_baza("ne postoji")
        st.stop()
    try:
        runovi = data.load_runs(data.db_key())
    except StoreError as e:
        components.show_store_error(e)
        return
    if runovi.is_empty():
        prazna_baza("je prazna")
        st.stop()

    sacuvaj_odabir()
    stranica = st.navigation(
        {
            "Rezultati": [
                st.Page(
                    "views/runs.py", title="Pregled", icon=":material/grid_view:", default=True
                ),
                st.Page("views/distribution.py", title="Distribucija", icon=":material/bar_chart:"),
                st.Page("views/progress.py", title="Napredak", icon=":material/trending_up:"),
                st.Page("views/fields.py", title="Polja", icon=":material/grid_on:"),
                st.Page("views/compare.py", title="Usporedba", icon=":material/compare_arrows:"),
            ]
        }
    )
    with st.sidebar:
        if stranica.title in STRANICE_S_ODABIROM:
            bocna_traka(runovi)
        st.caption(f"Baza: {data.db_path().name}", help=str(data.db_path()))
    stranica.run()


main()
