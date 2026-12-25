"""Stranica „Pregled”: najviši prosjek, tri brojke i tablica odabranih evaluacija."""

from datetime import UTC, datetime

import polars as pl
import streamlit as st

from yamb_env.dashboard import components, data
from yamb_env.errors import StoreError

STATUS = {"running": "● u tijeku", "finished": "✓ završen", "failed": "✕ neuspio"}
VRSTA = {"eval": "evaluacija", "live": "uživo", "human": "čovjek"}
POJMOVI = {
    "Evaluacija": "niz partija kojima se mjeri snaga jednog igrača.",
    "Generacija": "verzija agenta. Svaka iduća dulje je učila.",
    "Bot i agent": "bot igra po čvrstim pravilima, a agent uči iz partija. "
    "Bot greedy uvijek upisuje tamo gdje odmah dobiva najviše bodova, a random igra nasumično.",
}


def filtriraj(runovi: pl.DataFrame) -> pl.DataFrame:
    """Runovi prema odabiru u bočnoj traci; prazan odabir znači „bez filtra”."""
    if not st.session_state.get("show_unfinished", False):
        runovi = runovi.filter(pl.col("status") == "finished")
    for kljuc, stupac in (
        ("sel_players", "player_name"),
        ("sel_generations", "generation"),
        ("sel_run_ids", "run_id"),
    ):
        odabrano = st.session_state.get(kljuc, [])
        if odabrano:
            runovi = runovi.filter(pl.col(stupac).is_in(odabrano))
    return runovi


def lokalno_vrijeme(utc: str) -> str:
    """Vrijeme iz baze (UTC) kao lokalno, bez sekundi."""
    vrijeme = datetime.fromisoformat(utc).replace(tzinfo=UTC)
    return vrijeme.astimezone().strftime("%Y-%m-%d %H:%M")


def zakljucak(runovi: pl.DataFrame) -> tuple[str, str]:
    """Naslov i uvodna rečenica: najviši prosjek i svi igrači koji ga dijele."""
    s_prosjekom = runovi.drop_nulls("mean")
    if s_prosjekom.is_empty():
        return "Još nema odigranih partija", "Prosjek se računa čim evaluacija upiše prvu partiju."

    najvisi = max(s_prosjekom["mean"].to_list())
    najbolji = s_prosjekom.filter(pl.col("mean") == najvisi)
    # dict.fromkeys izbaci ponavljanja (isti igrač u dva runa), a zadrži redoslijed.
    imena = list(dict.fromkeys(components.player_label(r) for r in najbolji.iter_rows(named=True)))
    if len(imena) == 1:
        tko = f"Postigao ga je {imena[0]}."
    else:
        tko = f"Dijele ga {', '.join(imena[:-1])} i {imena[-1]}."
    naslov = f"Najviši prosjek je {components.fmt(najvisi)} boda po partiji"
    return (
        naslov,
        f"{tko} Ispod su sve odabrane evaluacije, od najboljeg prosjeka prema najslabijem.",
    )


def tablica(runovi: pl.DataFrame) -> None:
    """Jedan redak po evaluaciji; stupci se mogu poredati klikom na zaglavlje."""
    prikaz = runovi.select(
        pl.col("player_name").alias("Igrač"),
        pl.col("generation").alias("Generacija"),
        pl.col("mean").alias("Prosjek"),
        pl.col("mean").alias("Usporedba prosjeka"),
        pl.col("games_done").alias("Partija"),
        pl.col("kind").replace(VRSTA).alias("Vrsta"),
        pl.col("status").replace(STATUS).alias("Status"),
        pl.col("started_at").map_elements(lokalno_vrijeme, pl.String).alias("Datum"),
    )
    # Styler mijenja samo ispis (decimalni zarez, „—”), pa se stupci i dalje redaju kao brojevi.
    stil = prikaz.to_pandas().style.format(
        {
            "Generacija": lambda x: components.fmt(x, 0),
            "Prosjek": components.fmt,
            "Partija": lambda x: components.fmt(x, 0),
        }
    )
    najvisi = max(runovi["mean"].drop_nulls().to_list(), default=1.0)
    st.dataframe(
        stil,
        hide_index=True,
        width="content",
        height="content",
        placeholder="—",
        column_config={
            "Usporedba prosjeka": st.column_config.ProgressColumn(
                min_value=0, max_value=najvisi, format=" "
            )
        },
    )


def prikazi() -> None:
    """Zaključak, tri brojke i tablica evaluacija prema odabiru u bočnoj traci."""
    kljuc = data.db_key()
    try:
        runovi = filtriraj(data.load_runs(kljuc))
        sazetak = data.load_run_summary(kljuc, tuple(runovi["run_id"]))
    except StoreError as e:
        components.show_store_error(e)
        return
    if runovi.is_empty():
        components.empty_state("Nijedna evaluacija ne odgovara odabiru.")
        return

    # Lijevo spajanje zadržava i runove bez partija; prosjek im je null i idu na dno.
    # Prazan sažetak nema tipove stupaca, pa bi spajanje bez pretvorbe puklo.
    prosjeci = sazetak.select(pl.col("run_id").cast(pl.Int64), pl.col("mean").cast(pl.Float64))
    runovi = runovi.join(prosjeci, on="run_id", how="left").sort(
        "mean", "run_id", descending=True, nulls_last=True
    )
    components.page_header("Pregled", *zakljucak(runovi))

    with st.container(horizontal=True, gap="large"):
        igraca = runovi.select("player_name", "generation").n_unique()
        st.metric("Igrači i generacije", igraca, width="content")
        st.metric("Evaluacije", runovi.height, width="content")
        partija = components.fmt(sum(runovi["games_done"].to_list()), 0)
        st.metric("Ukupno partija", partija, width="content")

    st.subheader("Evaluacije", anchor=False)
    tablica(runovi)
    components.glossary(POJMOVI)


prikazi()
