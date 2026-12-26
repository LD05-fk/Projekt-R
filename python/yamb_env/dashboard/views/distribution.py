"""Stranica „Distribucija”: histogrami rezultata, Gaussove krivulje i tablica."""

from typing import Any

import polars as pl
import streamlit as st

from yamb_env.dashboard import components, data
from yamb_env.errors import StoreError

NAJVISE_RUNOVA = 8
UVOD = (
    "Graf pokazuje koliko se često pojavljuje koji rezultat. Oblik pomaknut udesno znači "
    "bolje partije, a uži oblik ujednačeniju igru."
)
POJMOVI = {
    "Run": "jedno pokretanje evaluacije: jedan igrač i niz njegovih partija.",
    "n": "broj partija iz kojih je brojka izračunata.",
    "95 % CI (interval pouzdanosti)": "raspon u kojem se vrlo vjerojatno nalazi pravi prosjek. "
    "Što je više partija, to je uži.",
    "Std (standardna devijacija)": "koliko rezultati pojedinih partija tipično odstupaju "
    "od prosjeka.",
    "p10 i p90": "10 % partija završi ispod p10, a 10 % iznad p90. Između njih je 80 % partija.",
    "Gaussova krivulja": "zvonolika krivulja s istim prosjekom i raspršenošću. Pokazuje koliko "
    "su rezultati blizu normalnoj razdiobi.",
}


def odabrani_runovi(runovi: pl.DataFrame) -> list[dict[str, Any]]:
    """Solo runovi odabrani u bočnoj traci, redom kojim su odabrani (o njemu ovise boje)."""
    # Runove s više igrača (`eval --vs`) prikazuje MP-05-FE.
    solo = {r["run_id"]: r for r in runovi.iter_rows(named=True) if r["num_players"] == 1}
    return [solo[i] for i in st.session_state.get("sel_run_ids", []) if i in solo]


def naslov(runovi: list[dict[str, Any]], prosjeci: dict[int, float]) -> str:
    """Zaključak stranice: najviši prosjek i svi igrači koji ga dijele."""
    najvisi = max(prosjeci.values())
    imena = [components.player_label(r) for r in runovi if prosjeci[r["run_id"]] == najvisi]
    igraci = components.nabroji(imena)
    glagol = "ima" if len(set(imena)) == 1 else "imaju"
    return f"Najviši prosjek {glagol} {igraci}: {components.fmt(najvisi)} boda"


def tablica(sazetak: pl.DataFrame, oznake: dict[int, str]) -> None:
    """Jedan redak brojki po runu."""
    intervali = []
    for r in sazetak.iter_rows(named=True):
        pola_sirine = (r["ci95_high"] - r["ci95_low"]) / 2
        intervali.append(f"{components.fmt(r['mean'])} ± {components.fmt(pola_sirine)}")

    prikaz = sazetak.select(
        pl.Series("Run", [oznake[i] for i in sazetak["run_id"]]),
        "n",
        pl.Series("Prosjek ± 95 % CI", intervali),
        pl.col("std").alias("Std"),
        pl.col("median").alias("Medijan"),
        "p10",
        "p90",
    )
    # Styler mijenja samo ispis, pa se stupci i dalje redaju kao brojevi.
    ispis = {stupac: components.fmt for stupac in ("Std", "Medijan", "p10", "p90")}
    stil = prikaz.to_pandas().style.format({**ispis, "n": lambda x: components.fmt(x, 0)})
    st.dataframe(
        stil,
        hide_index=True,
        width="content",
        height="content",
        column_config={"Prosjek ± 95 % CI": st.column_config.TextColumn(alignment="right")},
    )


def prikazi() -> None:
    """Histogram i tablica za evaluacije odabrane u bočnoj traci."""
    kljuc = data.db_key()
    try:
        odabrani = odabrani_runovi(data.load_runs(kljuc))
        previse = len(odabrani) > NAJVISE_RUNOVA
        odabrani = odabrani[:NAJVISE_RUNOVA]
        s_partijama = [r for r in odabrani if r["games_done"] > 0]
        run_ids = tuple(r["run_id"] for r in s_partijama)
        totali = data.load_totals(kljuc, run_ids)
        sazetak = data.load_run_summary(kljuc, run_ids)
    except StoreError as e:
        components.show_store_error(e)
        return

    if not odabrani:
        st.caption("Distribucija")
        components.empty_state("Odaberi jednu ili više evaluacija u bočnoj traci.")
        return

    if s_partijama:
        prosjeci = dict(zip(sazetak["run_id"], sazetak["mean"], strict=True))
        components.page_header("Distribucija", naslov(s_partijama, prosjeci), UVOD)
    else:
        components.page_header("Distribucija", "Još nema odigranih partija")

    if previse:
        st.warning(f"Prikazano je prvih {NAJVISE_RUNOVA} evaluacija.")
    for r in odabrani:
        if r["games_done"] == 0:
            st.info(f"{components.run_label(r)} nije prikazan jer još nema nijednu partiju.")
    if not s_partijama:
        return

    # Za više runova crtaju se samo obrisi, bez krivulja, pa kvačica ne bi radila ništa.
    krivulja = False
    if len(run_ids) <= components.NAJVISE_ISPUNJENIH:
        krivulja = st.checkbox("Gaussova krivulja", value=True)

    oznake = {r["run_id"]: components.run_label(r) for r in s_partijama}
    po_runu = {i: totali.filter(pl.col("run_id") == i)["total"].to_numpy() for i in run_ids}
    boje = components.run_colors(run_ids, tamna=st.context.theme.type == "dark")
    # Histogram i krivulja računaju se izvan cachea: brzi su, a funkcija `pdf` ne može u cache.
    graf = components.distribution_figure(po_runu, oznake, boje, krivulja)
    st.plotly_chart(graf, width="stretch")

    st.subheader("Brojke", anchor=False)
    tablica(sazetak, oznake)
    components.glossary(POJMOVI)


prikazi()
