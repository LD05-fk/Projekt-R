"""E2E testovi stranice „Polja” nad pravom bazom (DASH-04-TEST)."""

import base64
import json
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from numpy.typing import NDArray
from streamlit.testing.v1 import AppTest

from yamb_env import stats
from yamb_env.dashboard.components import COL_LABELS, ROW_LABELS, fmt, postotak
from yamb_env.store import GameRecord, ResultStore

RunApp = Callable[..., AppTest]
STRANICA = "views/fields.py"
GREEDY = 4  # run_id bota `greedy` u testnoj bazi
MAX_MIN = [6, 7]


def slojevi(at: AppTest) -> list[dict[str, Any]]:
    """Obojeni i sivi sloj jedine toplinske mape na stranici."""
    assert not at.exception
    grafovi = at.get("plotly_chart")
    assert len(grafovi) == 1
    tragovi: list[dict[str, Any]] = json.loads(grafovi[0].proto.spec)["data"]
    assert [t["type"] for t in tragovi] == ["heatmap", "heatmap"]
    return tragovi


def vrijednosti(trag: dict[str, Any]) -> NDArray[np.float64]:
    """Tablica `z`; Plotly NumPy polja zapisuje kao base64."""
    z = trag["z"]
    polje = np.frombuffer(base64.b64decode(z["bdata"]), dtype=z["dtype"])
    return polje.reshape([int(n) for n in z["shape"].split(",")])


def ocekivano(db: Path, run_id: int = GREEDY) -> stats.FieldStats:
    """Očekivane brojke runa."""
    with ResultStore(db) as baza:
        return stats.field_stats(baza, run_id)


def dodaj_run(db: Path, status: str, partije: list[GameRecord]) -> int:
    """Noviji solo run bota `greedy` zadanog statusa."""
    with ResultStore(db) as baza:
        greedy = baza.get_or_create_player("greedy", generation=None, kind="bot", spec="greedy")
        run_id = baza.start_run(
            greedy, kind="eval", base_seed=5, games_requested=20, sort_dice=True, num_players=1
        )
        if partije:
            baza.add_games(run_id, partije)
        if status != "running":
            baza.finish_run(run_id, status)
        return run_id


def test_mapa_bodova_i_nula(dashboard_db: Path, run_app: RunApp) -> None:
    at = run_app(dashboard_db, STRANICA)
    at.selectbox(key="fields_run_id").set_value(GREEDY).run()
    polja = ocekivano(dashboard_db)

    boja, sivo = slojevi(at)
    assert boja["x"] == COL_LABELS
    assert boja["y"] == ROW_LABELS
    # Max i min su u prikazu bodova u sivom sloju, ali s ispisanom vrijednošću.
    bodovi = polja.mean_score.T.copy()
    natpisi = [[fmt(x) for x in redak] for redak in bodovi]
    assert [sivo["text"][i] for i in MAX_MIN] == [natpisi[i] for i in MAX_MIN]
    bodovi[MAX_MIN] = np.nan
    np.testing.assert_allclose(vrijednosti(boja), bodovi, atol=1e-9)

    at.segmented_control(key="fields_mode").set_value("Postotak nula").run()

    boja, _ = slojevi(at)
    np.testing.assert_allclose(vrijednosti(boja), polja.zero_rate.T, atol=1e-9)


def test_naslov_i_brojke(dashboard_db: Path, run_app: RunApp) -> None:
    at = run_app(dashboard_db, STRANICA)
    at.selectbox(key="fields_run_id").set_value(GREEDY).run()
    assert not at.exception
    polja = ocekivano(dashboard_db)

    udjeli = polja.zero_rate.mean(axis=0)
    redom = np.argsort(-udjeli)[:4]
    prvi = redom[0]
    assert at.title[0].value == (
        f"Najčešće propada {ROW_LABELS[prvi]}: nula u {postotak(udjeli[prvi])} upisa"
    )

    nule, po_stupcu = (t.value for t in at.dataframe)
    assert nule["Polje"].tolist() == [ROW_LABELS[i] for i in redom]
    assert nule["Udio nula"].tolist() == [postotak(udjeli[i]) for i in redom]
    assert po_stupcu["Stupac"].tolist() == COL_LABELS
    assert po_stupcu["Srednji dio"].tolist() == [fmt(x) for x in polja.middle_mean]
    assert at.metric[0].label == "Uspješne najave"
    assert at.metric[0].value == postotak(polja.announce_success_rate)


def test_bonus_po_stupcu(
    kopija_baze: Path, run_app: RunApp, make_records: Callable[[int, int], list[GameRecord]]
) -> None:
    # Botovi u testnoj bazi nikad nemaju bonus, pa bi se ondje uspoređivale same nule.
    # Od 4 partije bonus ima redom 4, 2, 0 i 1; polja 1–6 daju 6 · 10 = 60 ili 0 bodova.
    partije = make_records(4, 0)
    for i, partija in enumerate(partije):
        assert partija.cells is not None
        for stupac, s_bonusom in enumerate([4, 2, 0, 1]):
            partija.cells[stupac, :6] = 10 if i < s_bonusom else 0
    novi = dodaj_run(kopija_baze, "finished", partije)

    at = run_app(kopija_baze, STRANICA)

    assert not at.exception
    assert at.selectbox(key="fields_run_id").value == novi
    po_stupcu = at.dataframe[1].value
    assert po_stupcu["Stupac"].tolist() == COL_LABELS
    assert po_stupcu["Bonus"].tolist() == [postotak(x) for x in (1, 0.5, 0, 0.25)]


def test_bez_odabira_nudi_sve_a_otvara_najnoviju(dashboard_db: Path, run_app: RunApp) -> None:
    at = run_app(dashboard_db, STRANICA)

    izbor = at.selectbox(key="fields_run_id")
    assert izbor.options == [
        "random · run 5",
        "greedy · run 4",
        "test-agent g3 · run 3",
        "test-agent g2 · run 2",
        "test-agent g1 · run 1",
    ]
    assert izbor.value == 5


@pytest.mark.parametrize(
    ("odabir", "ponuda"),
    [
        ({"sel_players": ["greedy"]}, ["greedy · run 4"]),
        ({"sel_generations": [2, 3]}, ["test-agent g3 · run 3", "test-agent g2 · run 2"]),
        ({"sel_run_ids": [1, 4]}, ["test-agent g1 · run 1", "greedy · run 4"]),
    ],
)
def test_ponuda_prati_odabir_s_pregleda(
    dashboard_db: Path, run_app: RunApp, odabir: dict[str, list[Any]], ponuda: list[str]
) -> None:
    at = run_app(dashboard_db)
    for kljuc, vrijednost in odabir.items():
        at.multiselect(key=kljuc).set_value(vrijednost).run()
    at.switch_page(STRANICA).run()

    assert not at.exception
    assert at.selectbox(key="fields_run_id").options == ponuda


@pytest.mark.parametrize("status", ["running", "failed"])
def test_nedovrsena_evaluacija_samo_uz_kvacicu(
    kopija_baze: Path,
    run_app: RunApp,
    make_records: Callable[[int, int], list[GameRecord]],
    status: str,
) -> None:
    novi = dodaj_run(kopija_baze, status, make_records(20, 0))

    at = run_app(kopija_baze)
    at.switch_page(STRANICA).run()
    assert not at.exception
    assert at.selectbox(key="fields_run_id").value == 5
    assert f"greedy · run {novi}" not in at.selectbox(key="fields_run_id").options

    at.switch_page("views/runs.py").run()
    at.checkbox(key="show_unfinished").check().run()
    at.switch_page(STRANICA).run()
    assert not at.exception
    assert f"greedy · run {novi}" in at.selectbox(key="fields_run_id").options


def test_evaluacija_bez_partija(kopija_baze: Path, run_app: RunApp) -> None:
    novi = dodaj_run(kopija_baze, "finished", [])

    at = run_app(kopija_baze, STRANICA)

    assert not at.exception
    assert at.selectbox(key="fields_run_id").value == novi
    assert at.info[0].value == "Evaluacija nema partija."
    assert len(at.get("plotly_chart")) == 0
