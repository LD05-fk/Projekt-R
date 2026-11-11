"""Testovi naredbe `yamb watch` (CLI-02): greške prije sučelja i ispis nakon izlaska.

CliRunner nije terminal, pa se `WatchApp.run` zamjenjuje funkcijom koja vraća zadani Ishod.
"""

import sys
from typing import Any

import pytest
import typer
from typer.testing import CliRunner

from yamb_env.cli import app, watch
from yamb_env.cli.tui.app import Ishod
from yamb_env.cli.tui.watch_app import WatchApp

RUNNER = CliRunner(env={"NO_COLOR": "1", "COLUMNS": "100"})


def u_terminalu(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(sys.stdin, "isatty", lambda: True)
    monkeypatch.setattr(sys.stdout, "isatty", lambda: True)


def zamijeni_run(monkeypatch: pytest.MonkeyPatch, ishod: Ishod | None, greska: str = "") -> None:
    def lazni_run(self: WatchApp, *args: Any, **kwargs: Any) -> Ishod | None:
        self.greska = greska
        return ishod

    monkeypatch.setattr(WatchApp, "run", lazni_run)


def test_nepostojeci_igrac_je_greska() -> None:
    rez = RUNNER.invoke(app, ["watch", "nepostojeci"])
    assert rez.exit_code == 1
    assert "Neispravna specifikacija igrača" in rez.stderr


def test_bez_terminala_izlazi_s_kodom_2() -> None:
    rez = RUNNER.invoke(app, ["watch", "random"])
    assert rez.exit_code == 2
    assert "yamb watch radi samo u terminalu" in rez.stderr


def test_kraj_partije_ispisuje_rezultat_i_naredbu_za_ponavljanje(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setenv("TERM", "dumb")  # bez ANSI kodova u ispisu
    u_terminalu(monkeypatch)
    zamijeni_run(monkeypatch, Ishod(42, 123, "kraj"))
    watch._gledaj("random", 42, None)  # kraj ne baca Exit (izlazni kod 0)
    izlaz = capsys.readouterr().out
    assert "Kraj partije! Konačni rezultat: 123" in izlaz
    assert "Istu partiju ponovi s: yamb watch random --seed 42" in izlaz


@pytest.mark.parametrize(("kako", "kod"), [("prekid", 0), ("ctrl+c", 1)])
def test_prekid_ispisuje_poruku_a_kod_ovisi_o_nacinu(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], kako: str, kod: int
) -> None:
    monkeypatch.setenv("TERM", "dumb")  # bez ANSI kodova u ispisu
    u_terminalu(monkeypatch)
    zamijeni_run(monkeypatch, Ishod(42, 0, kako))
    with pytest.raises(typer.Exit) as info:
        watch._gledaj("random", 42, None)
    assert info.value.exit_code == kod
    assert "Gledanje prekinuto (seed 42)." in capsys.readouterr().out


def test_greska_igraca_ide_u_stderr_s_kodom_1(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    u_terminalu(monkeypatch)
    zamijeni_run(monkeypatch, Ishod(42, 0, "greska"), "Igrač los vratio je nedopuštenu akciju 0.")
    with pytest.raises(typer.Exit) as info:
        watch._gledaj("random", 42, None)
    assert info.value.exit_code == 1
    assert "vratio je nedopuštenu akciju 0" in capsys.readouterr().err
