"""Zajedničke komponente dashboarda: oznake, boje, brojevi s decimalnim zarezom, poruke."""

import math
from collections.abc import Mapping, Sequence
from typing import Any, Literal

import numpy as np
import plotly.graph_objects as go
import polars as pl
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
# Referentne linije: siva koja je čitljiva u svijetloj i tamnoj temi.
SIVA = "#808080"

# Toplinska mapa iz skice DASH-01-DES: od podloge prema punoj boji.
PLAVA_SVIJETLA = ["#f3f7fc", "#9dc8f7", "#338ced", "#0e3d7e"]
PLAVA_TAMNA = ["#232323", "#0f4a96", "#338ced", "#b6d5f8"]
CRVENA_SVIJETLA = ["#fdf5f4", "#f6b3ae", "#dc5a5a", "#8c1d1d"]
CRVENA_TAMNA = ["#232323", "#7a2626", "#dc5a5a", "#f8c4c4"]
# Raspon boja za bodove je stalan, da ista boja znači isto u svakoj evaluaciji.
NAJVISE_BODOVA = 45.0
# Max i min su upisane vrijednosti; bodove donosi tek srednji dio.
REDCI_BEZ_BODOVA = [ROW_LABELS.index("max"), ROW_LABELS.index("min")]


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


def difference_figure(diff: float, ci: tuple[float, float], boja: str) -> go.Figure:
    """Razlika prosjeka B − A: točka, crta 95 % CI i okomita linija na nuli."""
    donja, gornja = ci
    graf = go.Figure()
    graf.add_vline(x=0, line_dash="dash", line_color=SIVA, line_width=1.5)
    graf.add_trace(
        go.Scatter(
            x=[donja, gornja],
            y=[0, 0],
            mode="lines",
            line={"color": boja, "width": 4},
            hoverinfo="skip",
        )
    )
    graf.add_trace(
        go.Scatter(
            x=[diff],
            y=[0],
            mode="markers",
            marker={"color": boja, "size": 14},
            hovertemplate=(
                f"razlika {fmt(diff)}<br>95 % CI {fmt(donja)} do {fmt(gornja)}<extra></extra>"
            ),
        )
    )

    # Nula je uvijek na grafu, jer o njoj ovisi presuda.
    najmanje = min(donja, 0.0)
    najvise = max(gornja, 0.0)
    rub = max(0.1 * (najvise - najmanje), 1.0)
    graf.update_layout(
        height=170,
        margin={"t": 10, "b": 10},
        separators=",\u00a0",
        showlegend=False,
        xaxis_title="Razlika B − A (bodovi po partiji)",
        xaxis_range=[najmanje - rub, najvise + rub],
        xaxis_zeroline=False,
        yaxis={"visible": False, "range": [-1, 1]},
    )
    return graf


def progress_figure(df: pl.DataFrame, baselines: pl.DataFrame | None, boja: str) -> go.Figure:
    """Krivulja napretka: pojasevi p10–p90 i 95 % CI, prosjek i referentni botovi.

    `df` ima redak po generaciji (`stats.progress`). Uz samo jednu generaciju nema pojaseva,
    nego točka prosjeka dobije okomitu crtu intervala.
    """
    graf = go.Figure()
    jedna_generacija = df.height == 1

    # Pojasevi idu prije prosjeka, da linija ostane povrh njih.
    if not jedna_generacija:
        _dodaj_pojas(graf, df, "p10", "p90", "p10–p90, 80 % partija", _prozirno(boja, 0.15))
        _dodaj_pojas(graf, df, "ci95_low", "ci95_high", "95 % CI", _prozirno(boja, 0.35))
    _dodaj_prosjek(graf, df, boja, s_intervalom=jedna_generacija)

    najvise = max(df["p90"].to_list())
    if baselines is not None:
        for bot in baselines.iter_rows(named=True):
            najvise = max(najvise, bot["mean"])
            graf.add_hline(
                y=bot["mean"],
                line_dash="dash",
                line_color=SIVA,
                line_width=1.5,
                annotation_text=f"{bot['player_name']} {fmt(bot['mean'])}",
                annotation_position="right",
            )

    graf.update_layout(
        legend={"orientation": "h", "yanchor": "bottom", "y": 1.02, "x": 0},
        # Obrnuto od crtanja: prosjek, CI, p10–p90.
        legend_traceorder="reversed",
        xaxis_title="Generacija",
        xaxis_dtick=1,
        yaxis_title="Konačni rezultat",
        # Os seže i do najboljeg bota, inače njegova linija može ostati izvan grafa.
        yaxis_range=[0, najvise * 1.08],
        # Desno mora stati natpis bota.
        margin_r=24 if baselines is None else 120,
    )
    return graf


def _prozirno(boja: str, prozirnost: float) -> str:
    """`"#257de0"` kao `"rgba(37, 125, 224, 0.15)"`; Plotly ispunu ne može zasebno zatamniti."""
    crvena = int(boja[1:3], 16)
    zelena = int(boja[3:5], 16)
    plava = int(boja[5:7], 16)
    return f"rgba({crvena}, {zelena}, {plava}, {prozirnost})"


def _dodaj_pojas(
    graf: go.Figure, df: pl.DataFrame, donja: str, gornja: str, naziv: str, ispuna: str
) -> None:
    """Pojas su dvije nevidljive linije: gornja, pa donja s ispunom do prethodne."""
    generacije = df["generation"].to_list()
    zajednicko = {"mode": "lines", "line_width": 0, "hoverinfo": "skip", "legendgroup": naziv}
    graf.add_trace(go.Scatter(x=generacije, y=df[gornja].to_list(), showlegend=False, **zajednicko))
    graf.add_trace(
        go.Scatter(
            x=generacije,
            y=df[donja].to_list(),
            fill="tonexty",
            fillcolor=ispuna,
            name=naziv,
            **zajednicko,
        )
    )


def _dodaj_prosjek(graf: go.Figure, df: pl.DataFrame, boja: str, *, s_intervalom: bool) -> None:
    """Linija prosjeka s točkama; prva i zadnja generacija imaju ispisanu vrijednost."""
    oblacici = []
    for r in df.iter_rows(named=True):
        oblacici.append(
            f"Generacija {r['generation']}<br>prosjek {fmt(r['mean'])}"
            f"<br>95 % CI [{fmt(r['ci95_low'])}; {fmt(r['ci95_high'])}]"
            f"<br>p10–p90: {fmt(r['p10'])} – {fmt(r['p90'])}<br>n = {fmt(r['n'], 0)}"
        )
    prosjeci = df["mean"].to_list()
    natpisi = [""] * len(prosjeci)
    natpisi[0] = fmt(prosjeci[0])
    natpisi[-1] = fmt(prosjeci[-1])

    interval = None
    if s_intervalom:
        # CI je simetričan oko prosjeka, pa je dovoljna jedna duljina.
        pola_sirine = (df["ci95_high"] - df["mean"]).to_list()
        interval = {"type": "data", "array": pola_sirine, "color": boja}

    graf.add_trace(
        go.Scatter(
            x=df["generation"].to_list(),
            y=prosjeci,
            mode="lines+markers+text",
            line={"color": boja, "width": 2.5},
            marker_size=8,
            text=natpisi,
            textposition="top center",
            error_y=interval,
            name="prosjek",
            hovertext=oblacici,
            hovertemplate="%{hovertext}<extra></extra>",
        )
    )


def board_heatmap(
    mean_score: NDArray[np.float64],
    zero_rate: NDArray[np.float64],
    *,
    mode: Literal["mean", "zero"],
    n: int,
    tamna: bool = False,
) -> go.Figure:
    """Toplinska mapa ploče 14×4: prosječni bodovi ili postotak nula po polju.

    Tablice su oblika [4, 14] (stupac, redak), kao u `stats.FieldStats`. Boju prikaza bira
    `mode`, a oblačić uvijek ima i bodove i postotak nula.
    """
    # Na ploči su retci dolje, a stupci desno, pa se [stupac, redak] zamijeni u [redak, stupac].
    bodovi = mean_score.T
    nule = zero_rate.T
    vrijednosti = bodovi if mode == "mean" else nule

    # Sive ćelije: nema podatka ili (u prikazu bodova) max i min.
    sivo = np.isnan(vrijednosti)
    if mode == "mean":
        sivo[REDCI_BEZ_BODOVA] = True
        najvise = max(NAJVISE_BODOVA, float(vrijednosti[~sivo].max(initial=0)))
        ljestvica = PLAVA_TAMNA if tamna else PLAVA_SVIJETLA
        traka = {"title_text": "bodovi"}
    else:
        najvise = 1.0
        ljestvica = CRVENA_TAMNA if tamna else CRVENA_SVIJETLA
        traka = {"title_text": "nule", "tickformat": ".0%"}

    natpisi = []
    oblacici = []
    for i, redak in enumerate(ROW_LABELS):
        vrsta = "prosječni upis" if i in REDCI_BEZ_BODOVA else "boda"
        natpisi.append([fmt(x) if mode == "mean" else postotak(x) for x in vrijednosti[i]])
        oblacici.append(
            [
                f"{stupac} · {redak}<br>{fmt(bodovi[i, j])} {vrsta}, "
                f"{postotak(nule[i, j])} nula<br>(n = {fmt(n, 0)})"
                for j, stupac in enumerate(COL_LABELS)
            ]
        )

    zajednicko = {
        "x": COL_LABELS,
        "y": ROW_LABELS,
        "texttemplate": "%{text}",
        "textfont_size": 14,
        "hovertext": oblacici,
        "hovertemplate": "%{hovertext}<extra></extra>",
        "xgap": 2,
        "ygap": 2,
    }
    graf = go.Figure()
    # Svaku ćeliju crta točno jedan sloj. Ćelija s NaN nema boju, ali bi joj Plotly ipak
    # ispisao tekst, pa se u drugom sloju tekst isprazni.
    graf.add_trace(
        go.Heatmap(
            z=np.where(sivo, np.nan, vrijednosti),
            text=np.where(sivo, "", natpisi),
            zmin=0,
            zmax=najvise,
            colorscale=ljestvica,
            colorbar=traka,
            **zajednicko,
        )
    )
    siva_podloga = "#303030" if tamna else "#ececec"
    graf.add_trace(
        go.Heatmap(
            z=np.where(sivo, 0.0, np.nan),
            text=np.where(sivo, natpisi, ""),
            zmin=0,
            zmax=1,
            colorscale=[siva_podloga, siva_podloga],
            showscale=False,
            **zajednicko,
        )
    )
    graf.update_layout(
        height=520,
        margin={"t": 40, "b": 10},
        separators=",\u00a0",
        # Bez "category" bi Plotly oznake 1–6 mogao čitati kao brojeve.
        yaxis={"type": "category", "autorange": "reversed", "showgrid": False},
        xaxis={"type": "category", "side": "top", "showgrid": False},
    )
    return graf


def postotak(udio: float) -> str:
    """`0.123` kao `"12 %"`; bez podatka `"—"`."""
    if math.isnan(udio):
        return "—"
    return f"{fmt(100 * udio, 0)}\u00a0%"
