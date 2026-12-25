"""Zajedničke komponente dashboarda: oznake, boje, brojevi s decimalnim zarezom, poruke."""

import math
from collections.abc import Mapping, Sequence
from typing import Any

import streamlit as st

from yamb_env.errors import StoreError

ROW_LABELS = [
    "1",
    "2",
    "3",
    "4",
    "5",
    "6",
    "max",
    "min",
    "dva para",
    "tris",
    "skala",
    "full",
    "poker",
    "yamb",
]
COL_LABELS = ["dolje ↓", "gore ↑", "slobodna", "najava"]

# Boje runova iz skice DASH-01-DES; iste su u .streamlit/config.toml (chartCategoricalColors).
BOJE_SVIJETLE = [
    "#257de0",
    "#dd5a14",
    "#009a7c",
    "#b98200",
    "#d9558c",
    "#008a17",
    "#6a4ce2",
    "#ec4647",
]
BOJE_TAMNE = [
    "#338ced",
    "#e76624",
    "#00a888",
    "#d28e05",
    "#e24d8b",
    "#0aac23",
    "#9887ef",
    "#eb6263",
]


def player_label(run: Mapping[str, Any]) -> str:
    """Oznaka igrača: `"greedy g3"` ili `"greedy"` bez generacije."""
    # Generacija može biti 0, pa se provjerava None, a ne istinitost.
    if run["generation"] is not None:
        return f"{run['player_name']} g{run['generation']}"
    return str(run["player_name"])


def run_label(run: Mapping[str, Any]) -> str:
    """Oznaka runa: `"greedy g3 · run 12"` ili `"greedy · run 12"` bez generacije."""
    return f"{player_label(run)} · run {run['run_id']}"


def run_colors(run_ids: Sequence[int], *, tamna: bool = False) -> dict[int, str]:
    """Boja po runu, redom iz palete za svijetlu ili tamnu temu."""
    paleta = BOJE_TAMNE if tamna else BOJE_SVIJETLE
    return {run_id: paleta[i % len(paleta)] for i, run_id in enumerate(run_ids)}


def fmt(x: float, decimals: int = 1) -> str:
    """Broj na hrvatski način: `fmt(612.345)` daje `"612,3"`, `fmt(24000, 0)` daje `"24 000"`."""
    if math.isnan(x):
        # npr. standardna devijacija jedne partije
        return "—"
    # Python piše 24,000.5; zamjena ide preko tablice da se zarez i točka ne pomiješaju.
    # Razmak je neprelomiv, pa se broj ne lomi na dva retka.
    return f"{x:,.{decimals}f}".translate(str.maketrans(",.", "\u00a0,"))


def page_header(stranica: str, zakljucak: str, uvod: str = "") -> None:
    """Zaglavlje stranice: sitno ime stranice, zaključak kao naslov i uvodna rečenica."""
    st.caption(stranica)
    st.title(zakljucak, anchor=False)
    if uvod:
        st.markdown(uvod)


def glossary(pojmovi: Mapping[str, str]) -> None:
    """Sklopivo objašnjenje pojmova na dnu stranice."""
    with st.expander("Što znače pojmovi na ovoj stranici?"):
        for pojam, objasnjenje in pojmovi.items():
            st.markdown(f"**{pojam}:** {objasnjenje}")


def empty_state(msg: str) -> None:
    """Poruka kad nema podataka za prikaz."""
    st.info(msg)


def show_store_error(e: StoreError) -> None:
    """Greška baze na stranici; ostatak stranice se ne izvodi."""
    st.error(str(e))
    st.stop()
