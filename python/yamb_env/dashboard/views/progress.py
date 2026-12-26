"""Stranica „Napredak”: prosjek s CI i p10–p90 po generaciji, uz referentne botove."""

import shlex

import polars as pl
import streamlit as st

from yamb_env.dashboard import components, data
from yamb_env.errors import StoreError

POJMOVI = {
    "Generacija": "verzija agenta. Svaka iduća dulje je učila.",
    "Referentni bot": "igrač bez generacija koji ne uči, pa mu je prosjek stalna mjera za "
    "usporedbu. Crta je prosjek njegove zadnje završene evaluacije.",
    "95 % CI (interval pouzdanosti)": "raspon u kojem se vrlo vjerojatno nalazi pravi prosjek. "
    "Što je više partija, to je uži.",
    "p10 i p90": "10 % partija završi ispod p10, a 10 % iznad p90. Između njih je 80 % partija.",
    "n": "broj partija iz kojih je brojka izračunata.",
}


def igraci_s_generacijama(runovi: pl.DataFrame) -> list[str]:
    """Igrači za koje `stats.progress` ima što vratiti (isti uvjeti kao ondje)."""
    s_generacijom = runovi.filter(
        pl.col("generation").is_not_null(),
        pl.col("kind") == "eval",
        pl.col("status") == "finished",
        pl.col("num_players") == 1,
    )
    return sorted(s_generacijom["player_name"].unique())


def zadani_igrac(igraci: list[str]) -> str:
    """Prvi igrač iz bočnog odabira koji ima generacije, inače prvi s popisa."""
    for igrac in st.session_state.get("sel_players", []):
        if igrac in igraci:
            return str(igrac)
    return igraci[0]


def zakljucak(napredak: pl.DataFrame) -> tuple[str, str]:
    """Naslov i uvodna rečenica: promjena prosjeka od prve do zadnje generacije."""
    prva = napredak.row(0, named=True)
    zadnja = napredak.row(-1, named=True)
    if napredak.height == 1:
        return (
            f"Generacija {prva['generation']} ima prosjek {components.fmt(prva['mean'])} boda",
            "Za krivulju napretka trebaju barem dvije generacije.",
        )

    razlika = zadnja["mean"] - prva["mean"]
    smjer = "porastao" if razlika >= 0 else "pao"
    return (
        f"Od {prva['generation']}. do {zadnja['generation']}. generacije prosjek je {smjer} "
        f"za {components.fmt(abs(razlika))} boda",
        f"S {components.fmt(prva['mean'])} na {components.fmt(zadnja['mean'])} boda po partiji.",
    )


def tablica(napredak: pl.DataFrame) -> None:
    """Jedan redak brojki po generaciji."""
    intervali = []
    for r in napredak.iter_rows(named=True):
        intervali.append(f"[{components.fmt(r['ci95_low'])}; {components.fmt(r['ci95_high'])}]")

    prikaz = napredak.select(
        pl.col("generation").alias("Generacija"),
        pl.col("mean").alias("Prosjek"),
        pl.Series("95 % CI", intervali),
        "p10",
        "p90",
        "n",
    )
    # Styler mijenja samo ispis, pa se stupci i dalje redaju kao brojevi.
    ispis = {stupac: components.fmt for stupac in ("Prosjek", "p10", "p90")}
    stil = prikaz.to_pandas().style.format({**ispis, "n": lambda x: components.fmt(x, 0)})
    st.dataframe(
        stil,
        hide_index=True,
        width="content",
        height="content",
        column_config={"95 % CI": st.column_config.TextColumn(alignment="right")},
    )


def prikazi() -> None:
    """Odabir igrača, graf napretka i tablica po generacijama."""
    kljuc = data.db_key()
    try:
        igraci = igraci_s_generacijama(data.load_runs(kljuc))
        if not igraci:
            # Bez `--db` bi naredba pisala u zadanu bazu, a ne u ovu.
            naredba = f"yamb fake-generations --db {shlex.quote(str(data.db_path()))}"
            st.caption("Napredak")
            components.empty_state(
                "Nijedan igrač nema evaluacija po generacijama. Pokreni ovu naredbu pa osvježi "
                f"stranicu:\n\n```bash\n{naredba}\n```"
            )
            return

        # Naslov je iznad odabira igrača, a ovisi o njemu, pa mu se mjesto ostavi unaprijed.
        zaglavlje = st.container()
        with st.container(horizontal=True, vertical_alignment="bottom", gap="large"):
            igrac = st.selectbox(
                "Igrač",
                igraci,
                index=igraci.index(zadani_igrac(igraci)),
                key="progress_player",
                width=280,
            )
            s_botovima = st.checkbox("Referentni botovi", key="show_baselines")

        napredak = data.load_progress(kljuc, igrac)
        botovi = data.load_baselines(kljuc) if s_botovima else None
    except StoreError as e:
        components.show_store_error(e)
        return

    with zaglavlje:
        components.page_header("Napredak", *zakljucak(napredak))

    boja = components.run_colors([0], tamna=st.context.theme.type == "dark")[0]
    st.plotly_chart(components.progress_figure(napredak, botovi, boja), width="stretch")

    st.subheader("Brojke po generaciji", anchor=False)
    if napredak.height > 1:
        st.caption(
            "Uz puno partija 95 % CI je toliko uzak da se na grafu gotovo ne vidi iza linije."
        )
    tablica(napredak)
    components.glossary(POJMOVI)


prikazi()
