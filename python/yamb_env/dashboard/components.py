"""Zajedničke komponente dashboarda: oznake, boje, brojevi s decimalnim zarezom, poruke."""

import math
from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np
import plotly.graph_objects as go
import streamlit as st
from numpy.typing import NDArray

from yamb_env import stats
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

# Do ovoliko runova distribucija ima ispunjene stupce; više slojeva ne može se čitati.
NAJVISE_ISPUNJENIH = 3
# Obrisi se razlikuju i crtom, ne samo bojom; susjedni runovi nikad nemaju istu.
CRTE = ["solid", "8px 4px", "2px 4px", "12px 4px 2px 4px"]


def player_label(run: Mapping[str, Any]) -> str:
    """Oznaka igrača: `"greedy g3"` ili `"greedy"` bez generacije."""
    # Generacija može biti 0, pa se provjerava None, a ne istinitost.
    if run["generation"] is not None:
        return f"{run['player_name']} g{run['generation']}"
    return str(run["player_name"])


def run_label(run: Mapping[str, Any]) -> str:
    """Oznaka runa: `"greedy g3 · run 12"` ili `"greedy · run 12"` bez generacije."""
    return f"{player_label(run)} · run {run['run_id']}"


def nabroji(imena: Sequence[str]) -> str:
    """Popis imena bez ponavljanja: `"a"`, `"a i b"`, `"a, b i c"`."""
    # dict.fromkeys izbaci ponavljanja (isti igrač u dva runa), a zadrži redoslijed.
    razlicita = list(dict.fromkeys(imena))
    if len(razlicita) == 1:
        return razlicita[0]
    return f"{', '.join(razlicita[:-1])} i {razlicita[-1]}"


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


def distribution_figure(
    totals_by_run: dict[int, NDArray[np.int64]],
    labels: dict[int, str],
    colors: dict[int, str],
    show_fit: bool,
) -> go.Figure:
    """Distribucija rezultata po runu, kao gustoća da veličina runa ne utječe na visinu.

    Do 3 runa crtaju se stupci širine 10 i, po želji, Gaussove krivulje. Za više runova
    crtaju se samo obrisi (razredi širine 20), bez krivulja.
    """
    graf = go.Figure()
    ispunjeno = len(totals_by_run) <= NAJVISE_ISPUNJENIH

    for i, (run_id, totali) in enumerate(totals_by_run.items()):
        if ispunjeno:
            _dodaj_stupce(graf, run_id, totali, labels[run_id], colors[run_id])
        else:
            crta = CRTE[i % len(CRTE)]
            _dodaj_obris(graf, run_id, totali, labels[run_id], colors[run_id], crta)

    # Krivulje idu nakon svih stupaca da ih stupci drugih runova ne prekriju.
    if ispunjeno and show_fit:
        for run_id, totali in totals_by_run.items():
            _dodaj_krivulju(graf, run_id, totali, labels[run_id], colors[run_id])

    graf.update_layout(
        barmode="overlay",
        separators=",\u00a0",
        showlegend=len(totals_by_run) > 1,
        legend={"orientation": "h", "yanchor": "bottom", "y": 1.02, "x": 0},
        xaxis_title="Konačni rezultat partije",
        yaxis_title="Gustoća",
        yaxis_tickformat=".3f",
        yaxis_rangemode="tozero",
    )
    return graf


def _dodaj_stupce(
    graf: go.Figure, run_id: int, totali: NDArray[np.int64], oznaka: str, boja: str
) -> None:
    """Poluprozirni stupci: jedan po razredu širine 10."""
    histogram = stats.score_histogram(totali, 10)
    oblacici = []
    for rub, broj in zip(histogram.edges[:-1], histogram.counts, strict=True):
        postotak = fmt(100 * broj / len(totali))
        oblacici.append(
            f"{oznaka}<br>razred [{rub:.0f}, {rub + 10:.0f})"
            f"<br>{fmt(broj, 0)} partija ({postotak} %)"
        )
    graf.add_trace(
        go.Bar(
            x=histogram.edges[:-1] + 5,  # sredina razreda
            y=histogram.density,
            width=10,
            opacity=0.45,
            marker_color=boja,
            name=oznaka,
            legendgroup=str(run_id),
            hovertext=oblacici,
            hovertemplate="%{hovertext}<extra></extra>",
        )
    )


def _dodaj_obris(
    graf: go.Figure, run_id: int, totali: NDArray[np.int64], oznaka: str, boja: str, crta: str
) -> None:
    """Crta kroz vrhove razreda širine 20 (širi razredi daju mirniju crtu)."""
    histogram = stats.score_histogram(totali, 20)
    graf.add_trace(
        go.Scatter(
            x=histogram.edges[:-1] + 10,  # sredina razreda
            y=histogram.density,
            mode="lines",
            line={"color": boja, "width": 2.25, "dash": crta},
            name=oznaka,
            legendgroup=str(run_id),
            hovertemplate=f"{oznaka}<br>prosjek {fmt(float(totali.mean()))}<extra></extra>",
        )
    )


def _dodaj_krivulju(
    graf: go.Figure, run_id: int, totali: NDArray[np.int64], oznaka: str, boja: str
) -> None:
    """Isprekidana Gaussova krivulja, malo šira od raspona rezultata."""
    if totali.min() == totali.max():
        # Bez raspršenosti (npr. samo jedna partija) krivulja ne postoji.
        return
    krivulja = stats.normal_fit(totali)
    x = np.linspace(totali.min() - 20, totali.max() + 20, 200)
    graf.add_trace(
        go.Scatter(
            x=x,
            y=krivulja.pdf(x),
            mode="lines",
            line={"color": boja, "width": 2, "dash": "dash"},
            name=oznaka,
            # Ista grupa: klik na legendu sakrije i stupce i krivulju.
            legendgroup=str(run_id),
            showlegend=False,
            hovertemplate=(
                f"{oznaka}<br>μ = {fmt(krivulja.mu)}, σ = {fmt(krivulja.sigma)}<extra></extra>"
            ),
        )
    )
