"""Testovi naredbe `yamb play` (CLI-01-FE2): pokretanje sučelja i ispis nakon izlaska.

CliRunner nije terminal, pa kroz njega `yamb play` samo javi grešku. Dio koji pokreće Textual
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


# --- pokretanje ---


def u_terminalu(monkeypatch: pytest.MonkeyPatch) -> None:
    """Ulaz i izlaz se predstavljaju kao pravi terminal."""
    monkeypatch.setattr(sys.stdin, "isatty", lambda: True)
    monkeypatch.setattr(sys.stdout, "isatty", lambda: True)


def test_bez_terminala_izlazi_s_kodom_2() -> None:
    """Bez TTY-ja (CliRunner) `yamb play` ne pokreće igru, nego javi da treba terminal."""
    rez = RUNNER.invoke(app, ["play", "--seed", "42"])
    assert rez.exit_code == 2
    assert "yamb play radi samo u terminalu" in rez.stderr


def test_kriv_seed_je_yamb_greska(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """`--seed -1` je greška okružja: poruka u stderr i kod 1, prije nego se sučelje pokrene."""
    u_terminalu(monkeypatch)
    with pytest.raises(typer.Exit) as info:
        play.play(seed=-1)
    assert info.value.exit_code == 1
    assert "seed mora biti" in capsys.readouterr().err


def test_u_terminalu_zastavica_tutorial_stize_do_aplikacije(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """U pravom terminalu `yamb play --tutorial` pokreće sučelje v2 s tutorialom."""
    pokrenute = []

    def lazni_run(self: YambApp, *args: Any, **kwargs: Any) -> Ishod:
        pokrenute.append(self.tutorial)
        return Ishod(42, 0, "kraj")

    monkeypatch.setattr(YambApp, "run", lazni_run)
    u_terminalu(monkeypatch)
    play.play(seed=42, tutorial=True)
    assert pokrenute == [True]


def test_unsorted_zastavica_stize_do_aplikacije(monkeypatch: pytest.MonkeyPatch) -> None:
    """`yamb play --unsorted` pokreće sučelje s nesloženim kockicama."""
    pokrenute = []

    def lazni_run(self: YambApp, *args: Any, **kwargs: Any) -> Ishod:
        pokrenute.append(self.unsorted)
        return Ishod(42, 0, "kraj")

    monkeypatch.setattr(YambApp, "run", lazni_run)
    u_terminalu(monkeypatch)
    play.play(seed=42, unsorted=True)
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
