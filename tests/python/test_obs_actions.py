"""Svojstveni testovi kodiranja opažanja, akcija i semantike `sort_dice` (ENV-02-TEST).

Nasumična stanja nastaju igranjem `_core.Game` s generiranim seedom: `hypothesis` bira
seed, `sort_dice` i niz indeksa, a indeks `i` u stanju s dopuštenim akcijama `d` igra
`d[i % len(d)]`. Najveći bodovi po retku i gornji zbroj ne prepisuju se iz Rusta nego se
računaju neovisnom referencom `tests/reference/yamb_ref.py`.
"""

import itertools
import random
from collections import Counter
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from typing import Any

import numpy as np
import pytest
from hypothesis import given, note
from hypothesis import strategies as st
from numpy.typing import NDArray

import yamb_ref
from yamb_env import _core, actions, constants, errors
from yamb_env.seeding import game_seed

# najveći bodovi po retku preko svih bacanja (redoslijed kockica ne utječe na bodove)
MAX_SCORE = np.array(
    [
        max(yamb_ref.score(r, d) for d in itertools.combinations_with_replacement(range(1, 7), 5))
        for r in range(14)
    ]
)
MAX_UPPER = int(MAX_SCORE[:6].sum())

# početci blokova ravnog opažanja (data-model.md §Opažanje)
FILLED, SCORES, DICE, ROLL, ANNOUNCED, UPPER = 0, 56, 112, 142, 145, 160

ObsDict = dict[str, NDArray[Any]]


def test_konstante_normalizacije() -> None:
    assert MAX_UPPER == 105
    assert MAX_SCORE.tolist() == [5, 10, 15, 20, 25, 30, 30, 30, 32, 38, 50, 68, 74, 90]


# --- nasumična stanja ---


@dataclass(frozen=True)
class Igranje:
    """Ulaz koji generira `hypothesis`; ispisuje se kao minimalni primjer pri padu."""

    seed: int
    sort_dice: bool
    indeksi: list[int]


@dataclass(frozen=True)
class Stanje:
    akcija: int | None  # akcija koja je dovela u ovo stanje (None za početno)
    obs: ObsDict
    flat: NDArray[np.float32]
    board: NDArray[np.int16]


def igranja(sort_dice: bool | None = None) -> st.SearchStrategy[Igranje]:
    """Igranja s nasumičnim `sort_dice` ili, ako je zadan, samo s tim."""
    # duljina se bira posebno: st.lists sam daje kratke liste (prosječno ~6 akcija), pa
    # stanja kasno u partiji (puni stupci, prisilna najava) ne bi nikad nastala
    indeksi = st.integers(0, 300).flatmap(
        lambda n: st.lists(st.integers(0, 101), min_size=n, max_size=n)
    )
    return st.builds(
        Igranje,
        seed=st.integers(0, 2**64 - 1),
        sort_dice=st.booleans() if sort_dice is None else st.just(sort_dice),
        indeksi=indeksi,
    )


def snimi(g: _core.Game, akcija: int | None) -> Stanje:
    return Stanje(akcija, g.obs_dict(), g.obs_flat(), g.board())


def odigraj(p: Igranje) -> tuple[_core.Game, list[Stanje]]:
    """Odigra `p` (do kraja indeksa ili partije); vrati igru i sva stanja redom."""
    g = _core.Game(p.seed, p.sort_dice, "dense")
    stanja = [snimi(g, None)]
    for i in p.indeksi:
        dopustene = np.flatnonzero(g.legal_mask())
        if len(dopustene) == 0:
            break
        a = int(dopustene[i % len(dopustene)])
        g.step(a)
        stanja.append(snimi(g, a))
    akcije = [s.akcija for s in stanja[1:]]
    note(f"odigrane akcije ({len(akcije)}): {akcije}")
    note(f"heks za Replay(seed={p.seed}, sort_dice={p.sort_dice}): {bytes(akcije).hex()}")
    return g, stanja


# --- opažanja ---


def dekodiraj_flat(flat: NDArray[np.float32]) -> ObsDict:
    """Ravno opažanje natrag u rječnik: popunjenost, bodovi × maks., kockice, bacanje, najava."""
    popunjeno = flat[FILLED:SCORES].reshape(4, 14)
    bodovi = flat[SCORES:DICE].reshape(4, 14) * MAX_SCORE
    np.testing.assert_allclose(bodovi, np.rint(bodovi), atol=1e-3)
    assert not bodovi[popunjeno == 0].any(), "bodovi u praznom polju"

    najava = flat[ANNOUNCED:UPPER]
    return {
        "board": np.where(popunjeno == 1, np.rint(bodovi), -1).astype(np.int16),
        "dice": (flat[DICE:ROLL].reshape(5, 6).argmax(axis=1) + 1).astype(np.uint8),
        "roll": np.int8(flat[ROLL:ANNOUNCED].argmax() + 1),
        "announced": np.int8(-1 if najava[14] == 1 else najava.argmax()),
        "turn": np.int16(popunjeno.sum()),
    }


def provjeri_flat(s: Stanje) -> None:
    flat = s.flat
    assert flat.shape == (constants.FLAT_OBS_DIM,)
    assert flat.dtype == np.float32
    assert flat.min() >= 0 and flat.max() <= 1

    assert flat[FILLED:SCORES].sum() == int(s.obs["turn"])
    # one-hot skupine: 5 kockica po 6, bacanje 3, najava 14 + "nema najave"
    for skupina in [*flat[DICE:ROLL].reshape(5, 6), flat[ROLL:ANNOUNCED], flat[ANNOUNCED:UPPER]]:
        assert sorted(skupina.tolist()) == [0.0] * (len(skupina) - 1) + [1.0], skupina


def provjeri_dict(s: Stanje) -> None:
    dekodirano = dekodiraj_flat(s.flat)
    assert dekodirano.keys() == s.obs.keys()
    for kljuc, polje in s.obs.items():
        assert dekodirano[kljuc].dtype == polje.dtype, kljuc
        np.testing.assert_array_equal(dekodirano[kljuc], polje, err_msg=kljuc)


def ocekivani_gornji(board: NDArray[np.int16]) -> NDArray[np.float32]:
    """Gornji zbroj stupca / 105 iz reference, istom f32 aritmetikom kao jezgra."""
    gornji = yamb_ref.column_totals(board)[:, 0]
    return gornji.astype(np.float32) / np.float32(MAX_UPPER)


@given(igranja())
def test_flat_oblik_raspon_i_one_hot(p: Igranje) -> None:
    for s in odigraj(p)[1]:
        provjeri_flat(s)


@given(igranja())
def test_flat_dekodiran_jednak_dict(p: Igranje) -> None:
    for s in odigraj(p)[1]:
        provjeri_dict(s)


@given(igranja())
def test_obs_board_jednak_game_board_i_gornji_zbroj(p: Igranje) -> None:
    for s in odigraj(p)[1]:
        assert s.obs["board"].dtype == s.board.dtype == np.int16
        np.testing.assert_array_equal(s.obs["board"], s.board)
        np.testing.assert_array_equal(s.flat[UPPER:], ocekivani_gornji(s.board))


# --- 100 000 dostižnih stanja, i s gornjim zbrojem > 60 ---

Politika = Callable[[random.Random, _core.Game], int]


def nasumicna(rng: random.Random, g: _core.Game) -> int:
    dopustene = np.flatnonzero(g.legal_mask())
    return int(dopustene[rng.randrange(len(dopustene))])


def gornja(rng: random.Random, g: _core.Game) -> int:
    """Lovi gornji dio: drži kockice vrijednosti koju još smije upisati gore, a upisuje
    u gornji redak s najviše bodova. Nasumična igra gotovo nikad ne prijeđe 60 gore."""
    maska, dice = g.legal_mask(), g.obs_dict()["dice"].tolist()
    upisi = [a for a in range(32, 88) if maska[a] and (a - 32) % 14 <= 5]
    if not upisi:
        return nasumicna(rng, g)
    vrijednosti = {(a - 32) % 14 + 1 for a in upisi}
    cilj = max(vrijednosti, key=lambda v: (dice.count(v), v))
    baci = sum(1 << i for i, d in enumerate(dice) if d != cilj)
    if baci and maska[baci]:
        return baci
    return max(upisi, key=lambda a: dice.count((a - 32) % 14 + 1) * ((a - 32) % 14 + 1))


def dostizna_stanja() -> Iterator[_core.Game]:
    """Partija i: seed game_seed(20261019, i), sort_dice za parne, gornja politika za
    i % 4 < 2, inače nasumična; daje početno stanje i stanje nakon svakog koraka."""
    for i in itertools.count():
        politika: Politika = gornja if i % 4 < 2 else nasumicna
        g = _core.Game(game_seed(20261019, i), i % 2 == 0, "dense")
        rng = random.Random(game_seed(20261020, i))
        yield g
        done = False
        while not done:
            _, done = g.step(politika(rng, g))
            yield g


def test_flat_100k_dostiznih_stanja() -> None:
    preko_60 = 0
    for n, g in enumerate(itertools.islice(dostizna_stanja(), 100_000)):
        flat, board = g.obs_flat(), g.board()
        if not (flat.min() >= 0 and flat.max() <= 1):
            pytest.fail(f"stanje {n}: vrijednosti izvan [0, 1] na {np.flatnonzero(flat > 1)}")
        # P34 izravno iz ploče, neovisno o jezgri i referenci
        gornji = np.where(board[:, :6] >= 0, board[:, :6], 0).sum(axis=1)
        ocekivano = gornji.astype(np.float32) / np.float32(MAX_UPPER)
        if not np.array_equal(flat[UPPER:], ocekivano):
            pytest.fail(f"stanje {n}: {flat[UPPER:]} ≠ {ocekivano}\n{board.tolist()}")
        preko_60 += int((gornji > 60).sum())
    # stanja stvarno pokrivaju gornji zbroj > 60
    assert preko_60 > 1000, preko_60


# --- akcije ---

UPUTNE_FUNKCIJE: dict[str, Callable[[actions.ActionInfo], int]] = {
    "reroll": lambda i: actions.reroll(i.mask),  # type: ignore[arg-type]
    "write": lambda i: actions.write(i.col, i.row),  # type: ignore[arg-type]
    "announce": lambda i: actions.announce(i.row),  # type: ignore[arg-type]
}


@pytest.mark.parametrize("a", range(1, 102))
def test_decode_pa_pomocna_funkcija(a: int) -> None:
    info = actions.decode(a)
    vrsta = "reroll" if a <= 31 else "write" if a <= 87 else "announce"
    assert info.kind == vrsta
    assert UPUTNE_FUNKCIJE[info.kind](info) == a

    potrebna = {"reroll": {"mask"}, "write": {"col", "row"}, "announce": {"row"}}[vrsta]
    for polje in ("mask", "col", "row"):
        vrijednost = getattr(info, polje)
        assert (vrijednost is not None) == (polje in potrebna), polje
    assert info.label.strip()


@pytest.mark.parametrize(
    "poziv",
    [
        lambda: actions.reroll(0),
        lambda: actions.reroll(32),
        lambda: actions.reroll(-1),
        lambda: actions.reroll(2**70),
        lambda: actions.write(4, 0),
        lambda: actions.write(0, 14),
        lambda: actions.write(-1, 0),
        lambda: actions.write(0, -1),
        lambda: actions.write(3, 14),
        lambda: actions.write(2**70, 0),
        lambda: actions.announce(-1),
        lambda: actions.decode(0),
        lambda: actions.decode(102),
        lambda: actions.decode(-1),
        lambda: actions.decode(255),
        lambda: actions.decode(2**70),
        lambda: actions.decode(-(2**70)),
    ],
    ids=[
        "reroll(0)",
        "reroll(32)",
        "reroll(-1)",
        "reroll(2**70)",
        "write(4,0)",
        "write(0,14)",
        "write(-1,0)",
        "write(0,-1)",
        "write(3,14)",
        "write(2**70,0)",
        "announce(-1)",
        "decode(0)",
        "decode(102)",
        "decode(-1)",
        "decode(255)",
        "decode(2**70)",
        "decode(-(2**70))",
    ],
)
def test_neispravni_argumenti(poziv: Callable[[], object]) -> None:
    with pytest.raises(errors.InvalidActionError) as info:
        poziv()
    assert info.value.code == "INVALID_ACTION"


# --- semantika sort_dice (D23) ---


def prijelazi_bacanja(
    g: _core.Game, stanja: list[Stanje], m: int
) -> Iterator[tuple[list[int], int, list[int]]]:
    """Svi REROLL prijelazi igranja `(kockice prije, maska, kockice poslije)`, a na kraju i
    REROLL(m) iz zadnjeg stanja ako je dopušten."""
    for prije, poslije in itertools.pairwise(stanja):
        if poslije.akcija is not None and poslije.akcija <= 31:
            assert int(poslije.obs["roll"]) == int(prije.obs["roll"]) + 1
            yield prije.obs["dice"].tolist(), poslije.akcija, poslije.obs["dice"].tolist()
    if g.legal_mask()[m]:
        prije_m = g.obs_dict()["dice"].tolist()
        g.step(m)
        yield prije_m, m, g.obs_dict()["dice"].tolist()


def zadrzane(dice: list[int], m: int) -> list[int]:
    return [d for i, d in enumerate(dice) if not m >> i & 1]


@given(igranja(sort_dice=True), st.integers(1, 31))
def test_sort_dice_bacanje_cuva_zadrzane(p: Igranje, m: int) -> None:
    g, stanja = odigraj(p)
    for s in stanja:
        dice = s.obs["dice"].tolist()
        assert dice == sorted(dice)
    for prije, maska, poslije in prijelazi_bacanja(g, stanja, m):
        assert poslije == sorted(poslije), (prije, maska, poslije)
        visak = Counter(zadrzane(prije, maska)) - Counter(poslije)
        assert not visak, f"{prije} REROLL({maska:#07b}) → {poslije}: izgubljeno {visak}"


@given(igranja(sort_dice=False), st.integers(1, 31))
def test_bez_sort_dice_zadrzane_na_istim_pozicijama(p: Igranje, m: int) -> None:
    g, stanja = odigraj(p)
    for prije, maska, poslije in prijelazi_bacanja(g, stanja, m):
        for i in range(5):
            if not maska >> i & 1:
                assert poslije[i] == prije[i], f"{prije} REROLL({maska:#07b}) → {poslije}"


@given(st.integers(0, 2**64 - 1))
def test_isti_seed_isti_multiskup_prvog_bacanja(seed: int) -> None:
    slozeno = _core.Game(seed, True, "dense").obs_dict()["dice"].tolist()
    neslozeno = _core.Game(seed, False, "dense").obs_dict()["dice"].tolist()
    assert slozeno == sorted(neslozeno)


def test_bez_sort_dice_kockice_nisu_slozene() -> None:
    """Kontrola prethodnih testova: bez `sort_dice` prikaz stvarno nije složen."""
    neslozenih = 0
    for seed in range(100):
        dice = _core.Game(seed, False, "dense").obs_dict()["dice"].tolist()
        neslozenih += dice != sorted(dice)
    assert neslozenih > 50
