"""Testovi naredbe `yamb play` uz sučelje v2 (CLI-01-FE2): izbor sučelja i ispis nakon izlaska.

CliRunner nije terminal, pa `yamb play` uvijek bira staro sučelje. Dio koji pokreće Textual
(`_igraj_tui`) ispituje se tako da se `YambApp.run` zamijeni funkcijom koja vraća zadani Ishod.
"""

import sys
from typing import Any

import pytest
import typer
from typer.testing import CliRunner

from yamb_env.cli import app, play
from yamb_env.cli.tui.app import Ishod, YambApp

RUNNER = CliRunner(env={"NO_COLOR": "1", "COLUMNS": "100"})


def zamijeni_run(monkeypatch: pytest.MonkeyPatch, ishod: Ishod | None) -> None:
    """`YambApp.run` odmah vraća `ishod`, bez terminala."""

    def lazni_run(self: YambApp, *args: Any, **kwargs: Any) -> Ishod | None:
        return ishod

    monkeypatch.setattr(YambApp, "run", lazni_run)


# --- izbor sučelja ---


def test_naredbe_koristi_staro_sucelje() -> None:
    """`--naredbe` radi kao staro sučelje: prompt i izlaz s q."""
    rez = RUNNER.invoke(app, ["play", "--naredbe", "--seed", "42"], input="q\n")
    assert rez.exit_code == 0
    assert "Partija prekinuta (seed 42)." in rez.output


def test_bez_terminala_koristi_staro_sucelje() -> None:
    """Bez TTY-ja (CliRunner) `yamb play` je staro sučelje čak i bez `--naredbe`."""
    rez = RUNNER.invoke(app, ["play", "--seed", "42"], input="q\n")
    assert rez.exit_code == 0
    assert "Partija prekinuta (seed 42)." in rez.output


def test_u_terminalu_zastavica_tutorial_stize_do_aplikacije(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """U pravom terminalu `yamb play --tutorial` pokreće sučelje v2 s tutorialom."""
    pokrenute = []

    def lazni_run(self: YambApp, *args: Any, **kwargs: Any) -> Ishod:
        pokrenute.append(self.tutorial)
        return Ishod(42, 0, "kraj")

    monkeypatch.setattr(YambApp, "run", lazni_run)
    monkeypatch.setattr(sys.stdin, "isatty", lambda: True)
    monkeypatch.setattr(sys.stdout, "isatty", lambda: True)
    play.play(seed=42, tutorial=True)
    assert pokrenute == [True]


# --- ispis nakon izlaska iz sučelja v2 ---


def test_kraj_partije_ispisuje_rezultat_i_seed(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    zamijeni_run(monkeypatch, Ishod(42, 123, "kraj"))
    play._igraj_tui(42, False, False)  # kraj partije ne baca Exit (izlazni kod 0)
    izlaz = capsys.readouterr().out
    assert "Kraj partije! Konačni rezultat: 123" in izlaz
    assert "Istu partiju ponovi s: yamb play --seed 42" in izlaz


def test_prekid_ispisuje_poruku_i_izlazi_s_kodom_0(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    zamijeni_run(monkeypatch, Ishod(42, 10, "prekid"))
    with pytest.raises(typer.Exit) as info:
        play._igraj_tui(42, False, False)
    assert info.value.exit_code == 0
    assert "Partija prekinuta (seed 42)." in capsys.readouterr().out


def test_ctrl_c_ispisuje_poruku_i_izlazi_s_kodom_1(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    zamijeni_run(monkeypatch, Ishod(7, 10, "ctrl+c"))
    with pytest.raises(typer.Exit) as info:
        play._igraj_tui(7, False, False)
    assert info.value.exit_code == 1
    assert "Partija prekinuta (seed 7)." in capsys.readouterr().out


def test_bez_ishoda_izlazi_s_kodom_1(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    zamijeni_run(monkeypatch, None)
    with pytest.raises(typer.Exit) as info:
        play._igraj_tui(42, False, False)
    assert info.value.exit_code == 1
    assert capsys.readouterr().out == ""
