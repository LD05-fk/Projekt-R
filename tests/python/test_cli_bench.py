"""Testovi naredbe `yamb bench` (ENV-05-BE, ENV-05-TEST): tablica, JSON i izlazni kodovi."""

import json

from typer.testing import CliRunner

from yamb_env.cli import app

RUNNER = CliRunner(env={"NO_COLOR": "1", "COLUMNS": "120"})

MALO = ["bench", "--num-envs", "64", "--steps", "6400"]

KLJUCEVI = {
    "steps_per_sec",
    "games_per_sec",
    "num_envs",
    "threads",
    "steps",
    "seconds",
    "obs_mode",
    "cpu",
    "yamb_env_version",
}


def test_ispisuje_tablicu() -> None:
    rez = RUNNER.invoke(app, MALO)
    assert rez.exit_code == 0, rez.output
    assert "yamb bench" in rez.stdout
    assert "koraka/s" in rez.stdout


def test_json_ima_tocno_kljuceve_iz_specifikacije() -> None:
    rez = RUNNER.invoke(app, [*MALO, "--threads", "2", "--obs-mode", "flat", "--json"])
    assert rez.exit_code == 0, rez.output

    podaci = json.loads(rez.stdout)
    assert set(podaci) == KLJUCEVI
    # 6400 koraka sa 64 partije = 100 poziva step
    assert podaci["steps"] == 6400
    assert podaci["num_envs"] == 64
    assert podaci["threads"] == 2
    assert podaci["obs_mode"] == "flat"
    assert podaci["steps_per_sec"] > 0


def test_koraci_se_zaokruzuju_navise_na_cijeli_poziv() -> None:
    rez = RUNNER.invoke(app, ["bench", "--num-envs", "8", "--steps", "81", "--json"])
    assert rez.exit_code == 0, rez.output
    assert json.loads(rez.stdout)["steps"] == 88


def test_neispravan_num_envs_izlazi_s_kodom_1() -> None:
    rez = RUNNER.invoke(app, ["bench", "--num-envs", "0", "--steps", "10"])
    assert rez.exit_code == 1
    assert "num_envs mora biti ≥ 1" in rez.stderr
    assert "Traceback" not in rez.output


def test_nepoznat_obs_mode_odbija_typer() -> None:
    rez = RUNNER.invoke(app, [*MALO, "--obs-mode", "krivo"])
    assert rez.exit_code == 2
