"""E2E testovi stranice „Napredak” nad pravom bazom (DASH-03-TEST)."""

import json
from collections.abc import Callable
from pathlib import Path
from typing import Any

import polars as pl
from streamlit.testing.v1 import AppTest
from typer.testing import CliRunner

from yamb_env import stats
from yamb_env.cli import app
from yamb_env.dashboard.components import fmt
from yamb_env.store import GameRecord, ResultStore

RunApp = Callable[..., AppTest]
STRANICA = "views/progress.py"


def graf(at: AppTest) -> dict[str, Any]:
    """Plotly zapis jedinog grafa na stranici."""
    assert not at.exception
    grafovi = at.get("plotly_chart")
    assert len(grafovi) == 1
    zapis: dict[str, Any] = json.loads(grafovi[0].proto.spec)
    return zapis


def napredak(db: Path) -> pl.DataFrame:
    """Očekivane brojke igrača `test-agent`."""
    with ResultStore(db) as baza:
        return stats.progress(baza, "test-agent")


def test_graf_i_tablica_odgovaraju_statistici(dashboard_db: Path, run_app: RunApp) -> None:
    at = run_app(dashboard_db, STRANICA)
    ocekivano = napredak(dashboard_db)

    # Botovi nemaju generacije, pa se ne nude.
    assert at.selectbox[0].options == ["test-agent"]

    # Pojas je gornja, pa donja granica; prosjek je zadnji.
    tragovi = graf(at)["data"]
    stupci = ["p90", "p10", "ci95_high", "ci95_low", "mean"]
    assert [t["y"] for t in tragovi] == [ocekivano[s].to_list() for s in stupci]
    assert all(t["x"] == [1, 2, 3] for t in tragovi)

    tablica = at.dataframe[0].value
    assert tablica["Generacija"].tolist() == [1, 2, 3]
    assert tablica["Prosjek"].tolist() == ocekivano["mean"].to_list()
    intervali = []
    for r in ocekivano.iter_rows(named=True):
        intervali.append(f"[{fmt(r['ci95_low'])}; {fmt(r['ci95_high'])}]")
    assert tablica["95 % CI"].tolist() == intervali
    assert tablica["p10"].tolist() == ocekivano["p10"].to_list()
    assert tablica["p90"].tolist() == ocekivano["p90"].to_list()
    assert tablica["n"].tolist() == [300] * 3


def test_referentni_botovi(dashboard_db: Path, run_app: RunApp) -> None:
    at = run_app(dashboard_db, STRANICA)
    assert "shapes" not in graf(at)["layout"]

    at.checkbox(key="show_baselines").check().run()

    raspored = graf(at)["layout"]
    with ResultStore(dashboard_db) as baza:
        greedy, random = stats.summary(baza, [4, 5])["mean"]
    assert sorted(crta["y0"] for crta in raspored["shapes"]) == [random, greedy]
    natpisi = {natpis["text"] for natpis in raspored["annotations"]}
    assert natpisi == {f"greedy {fmt(greedy)}", f"random {fmt(random)}"}


def test_pocetni_igrac_prati_odabir_s_pregleda(kopija_baze: Path, run_app: RunApp) -> None:
    argumenti = ["eval", "greedy", "--name", "drugi", "--generation", "1", "--games", "20"]
    rezultat = CliRunner().invoke(app, [*argumenti, "--db", str(kopija_baze)])
    assert rezultat.exit_code == 0, rezultat.output

    at = run_app(kopija_baze)
    # Bot je odabran prvi, ali nema generacije, pa se preskače.
    at.multiselect(key="sel_players").set_value(["greedy", "test-agent"]).run()
    at.switch_page(STRANICA).run()

    assert not at.exception
    assert at.selectbox[0].options == ["drugi", "test-agent"]
    assert at.selectbox[0].value == "test-agent"


def test_baza_bez_generacija_upucuje_na_naredbu(empty_db: Path, run_app: RunApp) -> None:
    rezultat = CliRunner().invoke(app, ["eval", "greedy", "--games", "20", "--db", str(empty_db)])
    assert rezultat.exit_code == 0, rezultat.output

    at = run_app(empty_db, STRANICA)

    assert not at.exception
    poruka = at.info[0].value
    assert "Nijedan igrač nema evaluacija po generacijama." in poruka
    # Naredba mora puniti otvorenu bazu, a ne zadanu.
    assert f"yamb fake-generations --db '{empty_db}'" in poruka
    assert len(at.get("plotly_chart")) == 0


def test_neuspjeli_i_run_s_vise_igraca_ne_mijenjaju_graf(
    kopija_baze: Path, run_app: RunApp, make_records: Callable[[int, int], list[GameRecord]]
) -> None:
    prije = napredak(kopija_baze)["mean"].to_list()
    with ResultStore(kopija_baze) as baza:
        agent = baza.get_or_create_player("test-agent", generation=3, kind="bot", spec="greedy")
        greedy = baza.get_or_create_player("greedy", generation=None, kind="bot", spec="greedy")
        solo_greedy = stats.summary(baza, [4])["mean"][0]
        # Noviji runovi od onih u testnoj bazi: neuspio i jedan s dva igrača.
        for igrac, broj_igraca, status in ((agent, 1, "failed"), (greedy, 2, "finished")):
            run_id = baza.start_run(
                igrac,
                kind="eval",
                base_seed=5,
                games_requested=20,
                sort_dice=True,
                num_players=broj_igraca,
            )
            baza.add_games(run_id, make_records(20, 0))
            baza.finish_run(run_id, status)

    at = run_app(kopija_baze, STRANICA)
    at.checkbox(key="show_baselines").check().run()

    zapis = graf(at)
    assert zapis["data"][-1]["y"] == prije
    assert solo_greedy in [crta["y0"] for crta in zapis["layout"]["shapes"]]
