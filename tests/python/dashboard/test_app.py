"""Poruka dashboarda kad nema što prikazati (DASH-01-FE)."""

from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

import yamb_env
from yamb_env.store import ResultStore

APP = Path(yamb_env.__file__).parent / "dashboard" / "app.py"


@pytest.mark.parametrize(("postoji", "razlog"), [(False, "ne postoji"), (True, "je prazna")])
def test_poruka_upucuje_na_otvorenu_bazu(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, postoji: bool, razlog: str
) -> None:
    baza = tmp_path / "moja baza.db"
    if postoji:
        ResultStore(baza).close()
    monkeypatch.setenv("YAMB_DB", str(baza))

    app = AppTest.from_file(APP, default_timeout=30).run()

    assert not app.exception
    poruka = app.info[0].value
    assert f"Baza `{baza}` {razlog}" in poruka
    # Razmak u putanji mora biti pod navodnicima da se naredba može kopirati.
    assert f"yamb eval random --db '{baza}'" in poruka
    assert baza.exists() == postoji
