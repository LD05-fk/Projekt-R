"""E2E testovi stranice „Distribucija” nad pravom bazom (DASH-02-TEST)."""

import base64
import json
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from numpy.typing import NDArray
from streamlit.testing.v1 import AppTest
from typer.testing import CliRunner

from yamb_env import stats
from yamb_env.cli import app
from yamb_env.dashboard.components import fmt
from yamb_env.store import GameRecord, ResultStore

RunApp = Callable[..., AppTest]
STRANICA = "views/distribution.py"


def odaberi(at: AppTest, run_ids: Sequence[int]) -> None:
    """Odaberi evaluacije u bočnoj traci i ponovno izvedi stranicu."""
    for run_id in run_ids:
        at.multiselect(key="sel_run_ids").select(run_id)
    at.run()
    assert not at.exception


def tragovi(at: AppTest) -> list[dict[str, Any]]:
    """Tragovi jedinog grafa na stranici."""
    grafovi = at.get("plotly_chart")
    assert len(grafovi) == 1
    podaci: list[dict[str, Any]] = json.loads(grafovi[0].proto.spec)["data"]
    return podaci


def niz(vrijednosti: Any) -> NDArray[Any]:
    """Plotly numpy nizove u JSON zapisuje kao base64, a ostale kao obične liste."""
    if isinstance(vrijednosti, dict):
        return np.frombuffer(base64.b64decode(vrijednosti["bdata"]), vrijednosti["dtype"])
    return np.array(vrijednosti)


def test_graf_i_tablica_odgovaraju_statistici(dashboard_db: Path, run_app: RunApp) -> None:
    at = run_app(dashboard_db, STRANICA)
    odaberi(at, [1, 2])  # test-agent g1 i g2

    stupci_g1, stupci_g2, krivulja_g1, krivulja_g2 = tragovi(at)
    assert [stupci_g1["type"], stupci_g2["type"]] == ["bar", "bar"]
    assert [krivulja_g1["type"], krivulja_g2["type"]] == ["scatter", "scatter"]
    assert stupci_g1["marker"]["color"] == krivulja_g1["line"]["color"]
    assert stupci_g2["marker"]["color"] == krivulja_g2["line"]["color"]
    assert stupci_g1["marker"]["color"] != stupci_g2["marker"]["color"]

    with ResultStore(dashboard_db) as baza:
        totali_g2 = baza.game_totals([2])["total"].to_numpy()
        sazetak = stats.summary(baza, [1, 2])
    histogram = stats.score_histogram(totali_g2, 10)
    np.testing.assert_array_equal(niz(stupci_g2["x"]), histogram.edges[:-1] + 5)
    np.testing.assert_array_equal(niz(stupci_g2["y"]), histogram.density)

    tablica = at.dataframe[0].value
    assert tablica["Run"].tolist() == ["test-agent g1 · run 1", "test-agent g2 · run 2"]
    assert tablica["n"].tolist() == [300, 300]
    prosjeci = []
    for r in sazetak.iter_rows(named=True):
        prosjeci.append(f"{fmt(r['mean'])} ± {fmt(r['mean'] - r['ci95_low'])}")
    assert tablica["Prosjek ± 95 % CI"].tolist() == prosjeci
    for stupac, polje in (("Std", "std"), ("Medijan", "median"), ("p10", "p10"), ("p90", "p90")):
        assert tablica[stupac].tolist() == sazetak[polje].to_list()


def test_kvacica_skriva_krivulje(dashboard_db: Path, run_app: RunApp) -> None:
    at = run_app(dashboard_db, STRANICA)
    odaberi(at, [1, 2])
    at.main.checkbox[0].uncheck().run()

    assert not at.exception
    assert [t["type"] for t in tragovi(at)] == ["bar", "bar"]


def test_bez_odabira_prikazuje_uputu(dashboard_db: Path, run_app: RunApp) -> None:
    at = run_app(dashboard_db, STRANICA)

    assert not at.exception
    assert at.info[0].value == "Odaberi jednu ili više evaluacija u bočnoj traci."
    assert len(at.get("plotly_chart")) == 0


def test_vise_od_osam_evaluacija(kopija_baze: Path, run_app: RunApp) -> None:
    for i in range(4):
        argumenti = ["eval", "greedy", "--name", f"dodatni-{i}", "--games", "20"]
        rezultat = CliRunner().invoke(app, [*argumenti, "--db", str(kopija_baze)])
        assert rezultat.exit_code == 0, rezultat.output

    at = run_app(kopija_baze, STRANICA)
    odaberi(at, range(1, 10))

    assert at.warning[0].value == "Prikazano je prvih 8 evaluacija."
    # Od 4 evaluacije nadalje crta se jedan obris po evaluaciji, bez Gaussovih krivulja.
    obrisi = tragovi(at)
    assert [t["type"] for t in obrisi] == ["scatter"] * 8
    assert len({t["line"]["color"] for t in obrisi}) == 8
    assert len(at.main.checkbox) == 0
    assert len(at.dataframe[0].value) == 8


@pytest.mark.parametrize(
    ("broj_igraca", "broj_partija", "obavijesti"),
    [
        # Partije s više igrača prikazuje MP-05-FE, pa se ovdje samo izostave.
        (2, 20, []),
        (1, 0, ["poseban · run 6 nije prikazan jer još nema nijednu partiju."]),
    ],
    ids=["dva igraca", "bez partija"],
)
def test_evaluacija_koja_se_ne_crta(
    kopija_baze: Path,
    run_app: RunApp,
    make_records: Callable[[int, int], list[GameRecord]],
    broj_igraca: int,
    broj_partija: int,
    obavijesti: list[str],
) -> None:
    with ResultStore(kopija_baze) as baza:
        igrac = baza.get_or_create_player("poseban", generation=None, kind="bot", spec="greedy")
        run_id = baza.start_run(
            igrac,
            kind="eval",
            base_seed=5,
            games_requested=20,
            sort_dice=True,
            num_players=broj_igraca,
        )
        baza.add_games(run_id, make_records(broj_partija, 0))
        baza.finish_run(run_id)
    assert run_id == 6

    at = run_app(kopija_baze, STRANICA)
    odaberi(at, [2, run_id])

    assert [t["name"] for t in tragovi(at)] == ["test-agent g2 · run 2"] * 2
    assert at.dataframe[0].value["Run"].tolist() == ["test-agent g2 · run 2"]
    assert [i.value for i in at.info] == obavijesti
