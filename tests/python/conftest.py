"""Zajednička postavka testova: `hypothesis` profili.

Oba profila vrte 200 primjera po svojstvu, bez vremenskog ograničenja po primjeru (jedan
primjer odigra do 300 akcija). U CI-ju (`CI` je postavljen) profil je deterministički, kao i
ostali testovi; lokalno svako pokretanje istražuje nove primjere. Profil se može izabrati i
ručno: `HYPOTHESIS_PROFILE=dev uv run pytest`.

Pad ispisuje minimalni primjer (seed, `sort_dice`, indekse) i, preko `note`, stvarno
odigrane akcije te `@reproduce_failure` blob za ponavljanje.
"""

import os

from hypothesis import settings

settings.register_profile("dev", max_examples=200, deadline=None, print_blob=True)
settings.register_profile("ci", settings.get_profile("dev"), derandomize=True, database=None)
settings.load_profile(os.environ.get("HYPOTHESIS_PROFILE", "ci" if os.environ.get("CI") else "dev"))
