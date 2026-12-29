"""Stranica „Polja”: toplinska mapa 14×4, polja s najviše nula, bonus, srednji dio i najave."""

from typing import Any

import numpy as np
import polars as pl
import streamlit as st

from yamb_env import stats
from yamb_env.dashboard import components, data
from yamb_env.errors import StoreError

BODOVI = "Prosječni bodovi"
NULE = "Postotak nula"
NAJVISE_NULA = 4  # toliko polja je u tablici „Najviše nula”
POJMOVI = {
    "Bonus": "udio partija u kojima je zbroj polja 1–6 donio dodatnih 30 bodova.",
    "Srednji dio": "prosječni bodovi iz polja max i min: razlika max − min puta broj u polju 1.",
    "Uspješna najava": "igrač je najavio polje i u njega upisao više od 0 bodova.",
    "n": "broj partija iz kojih je brojka izračunata.",
}


def ponuda(runovi: pl.DataFrame) -> dict[int, dict[str, Any]]:
    """Solo evaluacije prema odabiru u bočnoj traci; ako ništa ne odgovara, sve solo."""
    solo = {r["run_id"]: r for r in runovi.iter_rows(named=True) if r["num_players"] == 1}
    odabir = st.session_state
    odabrane = {i: solo[i] for i in odabir.get("sel_run_ids", []) if i in solo}
    if odabrane:
        return odabrane

    igraci = odabir.get("sel_players", [])
    generacije = odabir.get("sel_generations", [])
    s_nedovrsenima = odabir.get("show_unfinished", False)
    suzene = {
        i: r
        for i, r in solo.items()
        if (not igraci or r["player_name"] in igraci)
        and (not generacije or r["generation"] in generacije)
        and (s_nedovrsenima or r["status"] == "finished")
    }
    return suzene or solo


def nule_po_retku(polja: stats.FieldStats) -> list[tuple[str, float]]:
    """Redak i udio nula (prosjek svih stupaca), od najvećeg; prazno ako ploče nisu spremljene."""
    if np.isnan(polja.zero_rate).any():
        return []
    udjeli = [float(x) for x in polja.zero_rate.mean(axis=0)]
    return sorted(
        zip(components.ROW_LABELS, udjeli, strict=True), key=lambda par: par[1], reverse=True
    )


def tablica(stupci: dict[str, list[str]]) -> None:
    """Mala tablica: prvi stupac je naziv, a ostali su brojke poravnate desno."""
    brojke = list(stupci)[1:]
    st.dataframe(
        stupci,
        hide_index=True,
        width="content",
        height="content",
        column_config={s: st.column_config.TextColumn(alignment="right") for s in brojke},
    )


def brojke(polja: stats.FieldStats, nule: list[tuple[str, float]]) -> None:
    """Desni dio stranice: najviše nula, bonus i srednji dio po stupcu te najave."""
    if nule:
        st.subheader("Najviše nula", anchor=False)
        st.caption("Udio upisa s 0 bodova, prosjek svih stupaca")
        najvise = nule[:NAJVISE_NULA]
        tablica(
            {
                "Polje": [redak for redak, _ in najvise],
                "Udio nula": [components.postotak(udio) for _, udio in najvise],
            }
        )

    st.subheader("Bonus i srednji dio", anchor=False)
    tablica(
        {
            "Stupac": components.COL_LABELS,
            "Bonus": [components.postotak(x) for x in polja.upper_bonus_rate],
            "Srednji dio": [components.fmt(x) for x in polja.middle_mean],
        }
    )
    st.metric("Uspješne najave", components.postotak(polja.announce_success_rate))


def prikazi() -> None:
    """Odabir evaluacije i prikaza, toplinska mapa i brojke uz nju."""
    kljuc = data.db_key()
    try:
        runovi = ponuda(data.load_runs(kljuc))
        if not runovi:
            st.caption("Polja")
            components.empty_state("Nema evaluacija s jednim igračem.")
            return

        # Naslov je iznad odabira evaluacije, a ovisi o njoj, pa mu se mjesto ostavi unaprijed.
        zaglavlje = st.container()
        # Prije spremljene evaluacije više ne mora biti u ponudi.
        if st.session_state.get("fields_run_id") not in runovi:
            st.session_state.pop("fields_run_id", None)
        with st.container(horizontal=True, vertical_alignment="bottom", gap="large"):
            run_id = st.selectbox(
                "Evaluacija",
                list(runovi),
                format_func=lambda i: components.run_label(runovi[i]),
                key="fields_run_id",
                width=280,
            )
            prikaz = st.segmented_control(
                "Prikaz", [BODOVI, NULE], default=BODOVI, required=True, key="fields_mode"
            )
        polja = data.load_field_stats(kljuc, run_id)
    except ValueError:
        with zaglavlje:
            components.page_header("Polja", "Još nema odigranih partija")
        st.info("Evaluacija nema partija.")
        return
    except StoreError as e:
        components.show_store_error(e)
        return

    tamna = st.context.theme.type == "dark"
    nule = nule_po_retku(polja)
    if nule:
        redak, udio = nule[0]
        naslov = f"Najčešće propada {redak}: nula u {components.postotak(udio)} upisa"
    else:
        naslov = "Ploče ove evaluacije nisu spremljene"
    with zaglavlje:
        components.page_header(
            "Polja",
            naslov,
            "Ploča pokazuje gdje igrač skuplja bodove, a gdje ih gubi. "
            f"{'Svjetlija' if tamna else 'Tamnija'} boja znači veću vrijednost.",
        )

    lijevo, desno = st.columns([2, 1], gap="large")
    with lijevo:
        graf = components.board_heatmap(
            polja.mean_score,
            polja.zero_rate,
            mode="zero" if prikaz == NULE else "mean",
            n=runovi[run_id]["games_done"],
            tamna=tamna,
        )
        st.plotly_chart(graf, width="stretch")
        if prikaz != NULE:
            st.caption(
                "Polja max i min su siva jer pokazuju upisane vrijednosti. "
                "Bodove donosi tek srednji dio."
            )
    with desno:
        brojke(polja, nule)
    components.glossary(POJMOVI)


prikazi()
