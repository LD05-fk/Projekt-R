"""Testovi stranice „Usporedba” nad pravom bazom (DASH-05-TEST)."""

import base64
import json
from collections.abc import Callable
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from numpy.typing import NDArray
from streamlit.testing.v1 import AppTest
from typer.testing import CliRunner

from yamb_env import stats
from yamb_env.cli import app
from yamb_env.store import GameRecord, ResultStore

RunApp = Callable[..., AppTest]
STRANICA = "views/compare.py"
# run_id u testnoj bazi: g1 i g2 imaju isti seed, a g3 drugačiji. Greedy igra isto što i g2.
G1, G2, G3, GREEDY = 1, 2, 3, 4
NAPOMENA = "Obje evaluacije igrane su na istim kockicama (isti base_seed), pa je test uparen."


def otvori(run_app: RunApp, db: Path, run_a: int, run_b: int) -> AppTest:
    """Stranica „Usporedba” s odabranim evaluacijama A i B."""
    at = run_app(db, STRANICA)
    at.selectbox(key="compare_a").set_value(run_a)
    at.selectbox(key="compare_b").set_value(run_b).run()
    assert not at.exception
    return at


def ocekivano(db: Path, run_a: int, run_b: int) -> stats.Comparison:
    with ResultStore(db) as baza:
        return stats.compare(baza, run_a, run_b)


def zarez(x: float, oblik: str = ".1f") -> str:
    """Broj ispisan neovisno o kodu stranice: decimalni zarez i pravi minus."""
    return format(x, oblik).replace(".", ",").replace("-", "−")


def visine(trag: dict[str, Any]) -> NDArray[np.float64]:
    """Visine stupaca; Plotly NumPy polja zapisuje kao base64."""
    y = trag["y"]
    return np.frombuffer(base64.b64decode(y["bdata"]), dtype=y["dtype"])


def natpisi(at: AppTest) -> list[str]:
    return [c.value for c in at.caption]


def test_bolja_generacija(dashboard_db: Path, run_app: RunApp) -> None:
    at = otvori(run_app, dashboard_db, G1, G2)
    c = ocekivano(dashboard_db, G1, G2)

    assert [m.value for m in at.metric] == [
        zarez(c.mean_a),
        zarez(c.mean_b),
        zarez(c.diff, "+.1f"),
    ]
    interval = f"95 % CI {zarez(c.diff_ci95[0])} do {zarez(c.diff_ci95[1])}"
    assert interval in [natpis.replace("\u00a0", " ") for natpis in natpisi(at)]
    assert f"Upareni t-test · t = {zarez(c.t, '.2f')} · p < 0,0001" in [
        m.value for m in at.markdown
    ]
    assert NAPOMENA in natpisi(at)

    assert at.title[0].value == f"Evaluacija B je bolja za {zarez(c.diff)} boda po partiji"
    assert at.success[0].value == c.text
    assert c.text.startswith("Generacija 2 je bolja od generacije 1")
    assert not at.error
    assert not at.info

    # Prvi graf je razlika (crta intervala i točka), a drugi distribucije.
    razlika, distribucije = [json.loads(g.proto.spec)["data"] for g in at.get("plotly_chart")]
    assert razlika[0]["x"] == list(c.diff_ci95)
    assert razlika[1]["x"] == [c.diff]
    stupci = [trag for trag in distribucije if trag["type"] == "bar"]
    assert [trag["name"] for trag in stupci] == ["test-agent g1 · run 1", "test-agent g2 · run 2"]
    with ResultStore(dashboard_db) as baza:
        for trag, run_id in zip(stupci, [G1, G2], strict=True):
            totali = baza.game_totals([run_id])["total"].to_numpy()
            np.testing.assert_allclose(visine(trag), stats.score_histogram(totali, 10).density)


def test_losija_generacija(dashboard_db: Path, run_app: RunApp) -> None:
    at = otvori(run_app, dashboard_db, G2, G1)
    c = ocekivano(dashboard_db, G2, G1)

    assert at.title[0].value == f"Evaluacija B je lošija za {zarez(-c.diff)} boda po partiji"
    assert at.metric[2].value == zarez(c.diff)
    assert at.error[0].value == c.text
    assert "je lošija od" in c.text
    assert not at.success


def test_razlicit_seed_i_nedokazana_razlika(dashboard_db: Path, run_app: RunApp) -> None:
    at = otvori(run_app, dashboard_db, G2, G3)
    c = ocekivano(dashboard_db, G2, G3)
    assert c.verdict == "nije dokazano"

    assert at.title[0].value == "Razlika između evaluacija A i B nije dokazana"
    assert at.info[0].value == c.text
    assert not at.success
    assert not at.error
    redak = f"Welchov t-test · t = {zarez(c.t, '.2f')} · p = {zarez(c.p, '.4f')}"
    assert redak in [m.value for m in at.markdown]
    assert NAPOMENA not in natpisi(at)


def test_potpuno_jednake_partije(dashboard_db: Path, run_app: RunApp) -> None:
    # Isti bot na istim kockicama: svaka razlika je 0, pa t ne postoji.
    at = otvori(run_app, dashboard_db, GREEDY, G2)

    assert at.metric[2].value == "0,0"
    assert "Upareni t-test · t = — · p = 1,0000" in [m.value for m in at.markdown]
    assert NAPOMENA in natpisi(at)
    assert len(at.info) == 1


def test_ista_evaluacija(dashboard_db: Path, run_app: RunApp) -> None:
    at = otvori(run_app, dashboard_db, G2, G2)

    assert at.warning[0].value == "Odaberi dvije različite evaluacije."
    assert not at.get("plotly_chart")


@pytest.mark.parametrize(
    ("odabir", "par"),
    [
        ([], (4, 5)),
        ([3, 1, 2], (2, 3)),
        # Jedna odabrana evaluacija nije dovoljna za par.
        ([1], (4, 5)),
    ],
)
def test_zadani_par(
    dashboard_db: Path, run_app: RunApp, odabir: list[int], par: tuple[int, int]
) -> None:
    at = run_app(dashboard_db)
    at.multiselect(key="sel_run_ids").set_value(odabir).run()
    at.switch_page(STRANICA).run()

    assert not at.exception
    assert (at.selectbox(key="compare_a").value, at.selectbox(key="compare_b").value) == par


def test_nudi_samo_solo_evaluacije(
    kopija_baze: Path, run_app: RunApp, make_records: Callable[[int, int], list[GameRecord]]
) -> None:
    # Oba runa su završena i novija od ostalih, pa bi bez filtra postala zadani par.
    with ResultStore(kopija_baze) as baza:
        igrac = baza.get_or_create_player("greedy", generation=None, kind="bot", spec="greedy")
        for vrsta, broj_igraca in [("eval", 2), ("live", 1)]:
            run_id = baza.start_run(
                igrac,
                kind=vrsta,
                base_seed=5,
                games_requested=20,
                sort_dice=True,
                num_players=broj_igraca,
            )
            baza.add_games(run_id, make_records(20, 0))
            baza.finish_run(run_id, "finished")

    at = run_app(kopija_baze, STRANICA)

    assert not at.exception
    ponuda = [
        "random · run 5",
        "greedy · run 4",
        "test-agent g3 · run 3",
        "test-agent g2 · run 2",
        "test-agent g1 · run 1",
    ]
    for kljuc, zadani in [("compare_a", 4), ("compare_b", 5)]:
        izbornik = at.selectbox(key=kljuc)
        assert izbornik.options == ponuda
        assert izbornik.value == zadani


def test_manje_od_dvije_zavrsene(tmp_path: Path, run_app: RunApp) -> None:
    db = tmp_path / "yamb.db"
    rezultat = CliRunner().invoke(app, ["eval", "random", "--games", "20", "--db", str(db)])
    assert rezultat.exit_code == 0, rezultat.output
    # Druga evaluacija je još u tijeku, pa se ne smije nuditi.
    with ResultStore(db) as baza:
        igrac = baza.get_or_create_player("greedy", generation=None, kind="bot", spec="greedy")
        baza.start_run(
            igrac, kind="eval", base_seed=5, games_requested=20, sort_dice=True, num_players=1
        )

    at = run_app(db, STRANICA)

    assert not at.exception
    assert at.info[0].value == "Za usporedbu trebaju barem dvije završene evaluacije."


def test_evaluacija_bez_partija(kopija_baze: Path, run_app: RunApp) -> None:
    with ResultStore(kopija_baze) as baza:
        igrac = baza.get_or_create_player("greedy", generation=None, kind="bot", spec="greedy")
        novi = baza.start_run(
            igrac, kind="eval", base_seed=5, games_requested=20, sort_dice=True, num_players=1
        )
        baza.finish_run(novi, "finished")

    at = run_app(kopija_baze, STRANICA)

    assert not at.exception
    assert at.title[0].value == "Usporedba nije moguća"
    assert at.info[0].value == f"run {novi} nema partija"


def test_boja_ne_ovisi_o_p(
    dashboard_db: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Uvoz modula izvede cijelu stranicu, pa joj treba baza izvan repoa.
    monkeypatch.setenv("YAMB_DB", str(tmp_path / "prazna.db"))
    from yamb_env.dashboard.views.compare import verdict_kind

    c = ocekivano(dashboard_db, G1, G2)
    assert verdict_kind(replace(c, verdict="bolja", p=0.9)) == "success"
    assert verdict_kind(replace(c, verdict="lošija", p=0.9)) == "error"
    assert verdict_kind(replace(c, verdict="nije dokazano", p=0.001)) == "info"
