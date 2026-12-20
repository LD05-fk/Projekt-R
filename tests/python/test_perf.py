"""Testovi brzine okružja (ENV-05-TEST).

CI test ima nizak prag (200 000 koraka/s) jer je GitHub runner sporiji od laptopa;
hvata samo veliku regresiju. Lokalni test provjerava cilj D34 (≥ 1 000 000 koraka/s)
i pokreće se samo uz YAMB_PERF_LOCAL=1:

    YAMB_PERF_LOCAL=1 uv run pytest tests/python/test_perf.py -m perf

Izlaz `yamb bench` (JSON ključevi, izlazni kodovi) provjerava `test_cli_bench.py`.
"""

import json
import math
import os
import time

import pytest
from typer.testing import CliRunner

from yamb_env import YambVecEnv
from yamb_env.cli import app

pytestmark = pytest.mark.perf

SEED = 20261019
NUM_ENVS = 4096
ZAGRIJAVANJE = 10

CI_KORACI = 2_000_000
CI_PRAG = 200_000
LOKALNI_PRAG = 1_000_000


def test_ci_brzina_iznad_praga() -> None:
    env = YambVecEnv(NUM_ENVS, obs_mode="dict")
    env.reset(seed=SEED)
    for _ in range(ZAGRIJAVANJE):
        env.step(env.sample_legal_actions())

    poziva = math.ceil(CI_KORACI / NUM_ENVS)
    pocetak = time.perf_counter()
    for _ in range(poziva):
        env.step(env.sample_legal_actions())
    trajanje = time.perf_counter() - pocetak
    env.close()

    brzina = poziva * NUM_ENVS / trajanje
    assert brzina >= CI_PRAG, (
        f"{brzina:,.0f} koraka/s < prag {CI_PRAG:,} "
        f"(num_envs={NUM_ENVS}, obs_mode=dict, {poziva * NUM_ENVS:,} koraka, {os.cpu_count()} CPU)"
    )


@pytest.mark.skipif(
    os.environ.get("YAMB_PERF_LOCAL") != "1",
    reason="cilj D34 mjeri se samo na laptopu (YAMB_PERF_LOCAL=1)",
)
def test_lokalno_cilj_milijun_koraka() -> None:
    rez = CliRunner().invoke(app, ["bench", "--num-envs", str(NUM_ENVS), "--json"])
    assert rez.exit_code == 0, rez.output

    podaci = json.loads(rez.stdout)
    brzina = podaci["steps_per_sec"]
    assert brzina >= LOKALNI_PRAG, (
        f"{brzina:,.0f} koraka/s < prag {LOKALNI_PRAG:,} "
        f"(num_envs={podaci['num_envs']}, dretve={podaci['threads']}, "
        f"obs_mode={podaci['obs_mode']}, cpu={podaci['cpu']})"
    )
