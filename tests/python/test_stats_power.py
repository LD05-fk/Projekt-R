"""Simulacija lažno pozitivnih presuda (EVAL-04-TEST).

Oba uzorka imaju isti pravi prosjek, pa je svaka presuda „bolja” ili „lošija” pogrešna.
Uz 95 % CI očekuje se oko 5 % takvih (10 od 200). Seedovi su fiksni, pa je broj uvijek isti.
"""

import numpy as np
import pytest

from yamb_env.stats.compare import _test_razlike, _verdict

SIMULACIJA = 200
NAJVISE_LAZNIH = 20
N = 10_000


@pytest.mark.parametrize("paired", [True, False])
def test_lazno_pozitivnih_najvise_20_od_200(paired: bool) -> None:
    laznih = 0
    for seed in range(SIMULACIJA):
        rng = np.random.default_rng(seed)
        a = np.rint(rng.normal(600, 40, N)).astype(np.int64)
        if paired:
            b = a + np.rint(rng.normal(0, 15, N)).astype(np.int64)
        else:
            b = np.rint(rng.normal(600, 40, N)).astype(np.int64)

        _, ci, _, _ = _test_razlike(a, b, paired=paired, alpha=0.05)
        if _verdict(ci) != "nije dokazano":
            laznih += 1

    print(f"lažno pozitivnih (paired={paired}): {laznih} od {SIMULACIJA}")
    # Donja granica: test koji nikad ne proglasi razliku također bi bio pokvaren.
    assert 1 <= laznih <= NAJVISE_LAZNIH
