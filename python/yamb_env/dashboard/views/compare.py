"""Stranica „Usporedba”: dvije evaluacije, razlika s CI, test i presuda."""

from typing import Any

import polars as pl
import streamlit as st

from yamb_env import stats
from yamb_env.dashboard import components, data
from yamb_env.errors import StoreError

# Boja razlike na grafu prati okvir presude: (svijetla tema, tamna tema).
BOJE_PRESUDE = {
    "success": (components.BOJE_SVIJETLE[5], components.BOJE_TAMNE[5]),
    "error": (components.BOJE_SVIJETLE[7], components.BOJE_TAMNE[7]),
    "info": (components.BOJE_SVIJETLE[0], components.BOJE_TAMNE[0]),
}
POJMOVI = {
    "95 % CI razlike": "raspon u kojem se vrlo vjerojatno nalazi prava razlika B − A. "
    "Ako je cijeli iznad nule, B je bolja, a ako je cijeli ispod nule, B je lošija.",
    "Upareni t-test": "usporedba partiju po partiju, kad su obje evaluacije igrane "
    "s istim početnim seedom.",
    "Welchov t-test": "usporedba dviju odvojenih skupina partija, kad početni seed "
    "ili pravila nisu isti.",
    "t": "koliko je puta razlika veća od svoje uobičajene slučajne pogreške.",
    "p-vrijednost": "kolika je vjerojatnost ovakve ili veće razlike ako su igrači zapravo "
    "jednaki. Presuda se ne donosi po njoj, nego po intervalu.",
}


def verdict_kind(c: stats.Comparison) -> str:
    """Vrsta okvira presude: `"success"`, `"error"` ili `"info"`."""
    # Boja ovisi samo o presudi (cijeli CI iznad ili ispod 0), ne o p-vrijednosti (D61).
    if c.verdict == "bolja":
        return "success"
    if c.verdict == "lošija":
        return "error"
    return "info"


def ponuda(runovi: pl.DataFrame) -> dict[int, dict[str, Any]]:
    """Završene evaluacije s jednim igračem, najnovija prva."""
    opcije = {}
    for run in runovi.iter_rows(named=True):
        if run["kind"] == "eval" and run["status"] == "finished" and run["num_players"] == 1:
            opcije[run["run_id"]] = run
    return opcije


def zadani_par(opcije: list[int], odabrani: list[int]) -> tuple[int, int]:
    """Dvije najnovije evaluacije iz bočnog odabira (ili iz svih): starija je A, novija B."""
    kandidati = []
    for run_id in opcije:
        if run_id in odabrani:
            kandidati.append(run_id)
    if len(kandidati) < 2:
        kandidati = opcije
    return kandidati[1], kandidati[0]


def broj(x: float, decimale: int = 1, *, predznak: bool = False) -> str:
    """Broj s decimalnim zarezom i pravim minusom; uz `predznak` i s plusom."""
    tekst = components.fmt(x, decimale).replace("-", "−")
    if predznak and x > 0:
        return "+" + tekst
    return tekst


def naslov(c: stats.Comparison) -> str:
    """Zaključak stranice; puna imena evaluacija su u okviru presude."""
    if c.verdict == "nije dokazano":
        return "Razlika između evaluacija A i B nije dokazana"
    return f"Evaluacija B je {c.verdict} za {broj(abs(c.diff))} boda po partiji"


def redak_testa(c: stats.Comparison) -> str:
    """Vrsta testa, t i p, npr. „Upareni t-test · t = 32,07 · p < 0,0001”."""
    if c.test == "paired":
        test = "Upareni t-test"
    else:
        test = "Welchov t-test"

    # Vrlo mali p bi se zaokružio na 0,0000, kao da je slučajnost nemoguća.
    if c.p < 0.0001:
        p = "p < 0,0001"
    else:
        p = f"p = {broj(c.p, 4)}"
    return f"{test} · t = {broj(c.t, 2)} · {p}"


def odabir(opcije: dict[int, dict[str, Any]]) -> tuple[int, int]:
    """Dva izbornika; zadani par vrijedi dok korisnik ne odabere drugačije."""
    zadani_a, zadani_b = zadani_par(list(opcije), st.session_state.get("sel_run_ids", []))
    # Prije odabrana evaluacija možda više nije u ponudi.
    if st.session_state.get("compare_a") not in opcije:
        st.session_state["compare_a"] = zadani_a
    if st.session_state.get("compare_b") not in opcije:
        st.session_state["compare_b"] = zadani_b

    def oznaka(run_id: int) -> str:
        return components.run_label(opcije[run_id])

    with st.container(horizontal=True, gap="large"):
        run_a = st.selectbox(
            "Evaluacija A", list(opcije), format_func=oznaka, key="compare_a", width=280
        )
        run_b = st.selectbox(
            "Evaluacija B", list(opcije), format_func=oznaka, key="compare_b", width=280
        )
    return run_a, run_b


def presuda(c: stats.Comparison) -> None:
    """Rečenica presude u okviru u boji."""
    vrsta = verdict_kind(c)
    if vrsta == "success":
        st.success(c.text)
    elif vrsta == "error":
        st.error(c.text)
    else:
        st.info(c.text)


def brojke(c: stats.Comparison) -> None:
    """Prosjeci, razlika s intervalom i redak testa."""
    stupac_a, stupac_b, stupac_razlike = st.columns(3)
    stupac_a.metric("Prosjek A", broj(c.mean_a))
    stupac_b.metric("Prosjek B", broj(c.mean_b))
    stupac_razlike.metric("Razlika B − A", broj(c.diff, predznak=True))
    # Neprelomivi razmaci (\u00a0) drže interval u jednom retku i u uskom stupcu.
    interval = f"{broj(c.diff_ci95[0])}\u00a0do\u00a0{broj(c.diff_ci95[1])}"
    stupac_razlike.caption(f"95 % CI {interval}")

    st.markdown(redak_testa(c))
    if c.test == "paired":
        st.caption(
            "Obje evaluacije igrane su na istim kockicama (isti base_seed), pa je test uparen."
        )


def prikazi() -> None:
    """Odabir A i B, presuda, brojke i distribucije."""
    kljuc = data.db_key()
    try:
        opcije = ponuda(data.load_runs(kljuc))
        if len(opcije) < 2:
            st.caption("Usporedba")
            components.empty_state("Za usporedbu trebaju barem dvije završene evaluacije.")
            return

        # Naslov je iznad odabira, a ovisi o njemu, pa mu se mjesto ostavi unaprijed.
        zaglavlje = st.container()
        run_a, run_b = odabir(opcije)
        if run_a == run_b:
            with zaglavlje:
                st.caption("Usporedba")
            st.warning("Odaberi dvije različite evaluacije.")
            st.stop()

        usporedba = data.load_compare(kljuc, run_a, run_b)
        totali = data.load_totals(kljuc, (run_a, run_b))
    except ValueError as e:
        with zaglavlje:
            components.page_header("Usporedba", "Usporedba nije moguća")
        st.info(str(e))
        return
    except StoreError as e:
        components.show_store_error(e)
        return

    with zaglavlje:
        components.page_header("Usporedba", naslov(usporedba))
    presuda(usporedba)

    tamna = st.context.theme.type == "dark"
    boja_svijetla, boja_tamna = BOJE_PRESUDE[verdict_kind(usporedba)]
    if tamna:
        boja = boja_tamna
    else:
        boja = boja_svijetla

    lijevo, desno = st.columns(2, gap="large")
    with lijevo:
        st.subheader("Razlika B − A", anchor=False)
        st.caption(
            "Točka je izmjerena razlika, a crta 95 % CI. "
            "Ako crta prelazi nulu, razlika nije dokazana."
        )
        graf_razlike = components.difference_figure(usporedba.diff, usporedba.diff_ci95, boja)
        st.plotly_chart(graf_razlike, width="stretch")
    with desno:
        brojke(usporedba)

    st.subheader("Distribucije rezultata", anchor=False)
    po_runu = {}
    oznake = {}
    for run_id in (run_a, run_b):
        po_runu[run_id] = totali.filter(pl.col("run_id") == run_id)["total"].to_numpy()
        oznake[run_id] = components.run_label(opcije[run_id])
    boje = components.run_colors((run_a, run_b), tamna=tamna)
    graf = components.distribution_figure(po_runu, oznake, boje, show_fit=True)
    st.plotly_chart(graf, width="stretch")
    components.glossary(POJMOVI)


prikazi()
