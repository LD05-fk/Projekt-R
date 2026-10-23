"""Diferencijalni testovi: Rust jezgra (yamb_env._core) protiv neovisne Python reference.

Referenca `tests/reference/yamb_ref.py` napisana je samo iz dokumentacije pravila, pa svako
neslaganje znači grešku u jednoj od dvije implementacije. Poruka pada sadrži seed, broj
koraka, akcije do tada (heks, za `Replay`), stanje i obje vrijednosti.
"""

import itertools
import json
import random
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from numpy.typing import NDArray

import yamb_env
import yamb_ref
from yamb_env import _core
from yamb_env.seeding import game_seed

# konvencija seedova iz CORE-06: partija i ima seed game_seed(20261019, i), a nasumična
# politika generator random.Random(game_seed(20261020, i))
BASE_SEED = 20261019
POLICY_SEED = 20261020

SCORING_CASES = json.loads(
    (Path(__file__).parents[2] / "crates/yamb-core/tests/data/scoring_cases.json").read_text()
)

Politika = Callable[[random.Random, NDArray[np.bool_]], int]


def nasumicna(rng: random.Random, maska: NDArray[np.bool_]) -> int:
    dopustene = np.flatnonzero(maska)
    return int(dopustene[rng.randrange(len(dopustene))])


def bez_najave(rng: random.Random, maska: NDArray[np.bool_]) -> int:
    """Nikad ne najavljuje dobrovoljno, pa nakon 42 upisa nastupa prisilna najava."""
    bez = maska.copy()
    bez[88:] = False
    return nasumicna(rng, bez if bez.any() else maska)


def najavljuj(rng: random.Random, maska: NDArray[np.bool_]) -> int:
    """Najavljuje čim smije, inače igra nasumično."""
    najave = np.zeros_like(maska)
    najave[88:] = maska[88:]
    return nasumicna(rng, najave if najave.any() else maska)


class Partija:
    """Partija `i` po konvenciji seedova, igrana zadanom politikom."""

    def __init__(self, i: int, politika: Politika) -> None:
        self.i = i
        self.seed = game_seed(BASE_SEED, i)
        self.sort_dice = i % 2 == 0
        self.game = _core.Game(self.seed, self.sort_dice, "dense")
        self.politika = politika
        self.rng = random.Random(game_seed(POLICY_SEED, i))
        self.akcije: list[int] = []
        self.done = False

    def stanja(self) -> Iterator["Partija"]:
        """Daje partiju u početnom stanju i nakon svakog koraka, do kraja."""
        yield self
        while not self.done:
            a = self.politika(self.rng, self.game.legal_mask())
            _, self.done = self.game.step(a)
            self.akcije.append(a)
            yield self

    def opis(self) -> str:
        obs = self.game.obs_dict()
        ploca = "\n".join(
            f"  {ime:>8}: {obs['board'][c].tolist()}"
            for c, ime in enumerate(["dolje", "gore", "slobodna", "najava"])
        )
        return (
            f"partija i={self.i}: seed={self.seed}, sort_dice={self.sort_dice}, "
            f"seed politike={game_seed(POLICY_SEED, self.i)} ({self.politika.__name__}), "
            f"korak {len(self.akcije)}\n"
            f"akcije (heks): {bytes(self.akcije).hex()}\n"
            f"ploča (-1 = prazno):\n{ploca}\n"
            f"kockice {obs['dice'].tolist()}, bacanje {int(obs['roll'])}, "
            f"najava {int(obs['announced'])}, upisano {int(obs['turn'])}"
        )


def sva_stanja(politika: Politika) -> Iterator[Partija]:
    for i in itertools.count():
        yield from Partija(i, politika).stanja()


def razlika_maski(core: NDArray[np.bool_], ref: NDArray[np.bool_]) -> str:
    def opisi(maska: NDArray[np.bool_]) -> str:
        return ", ".join(yamb_ref.opis_akcije(int(a)) for a in np.flatnonzero(maska)) or "—"

    return (
        f"samo u _core:     {opisi(core & ~ref)}\n"
        f"samo u referenci: {opisi(ref & ~core)}\n"
        f"_core:     {opisi(core)}\n"
        f"referenca: {opisi(ref)}"
    )


def provjeri_masku(p: Partija, ocekivano: NDArray[np.bool_] | None = None) -> dict[str, Any]:
    """Usporedi masku `_core` s referencom (i s `ocekivano`, ako je zadano); vrati opažanje."""
    obs = p.game.obs_dict()
    core = p.game.legal_mask()
    ref = yamb_ref.legal_mask(obs["board"], int(obs["roll"]), int(obs["announced"]))
    if not np.array_equal(core, ref):
        pytest.fail(f"maska _core ≠ referenca\n{p.opis()}\n{razlika_maski(core, ref)}")
    if ocekivano is not None and not np.array_equal(core, ocekivano):
        pytest.fail(f"maska ≠ očekivana\n{p.opis()}\n{razlika_maski(core, ocekivano)}")
    return obs


# --- bodovanje ---


def test_score_sva_bacanja() -> None:
    neslaganja = []
    for dice in itertools.product(range(1, 7), repeat=5):
        for row in range(14):
            core, ref = _core.score(row, list(dice)), yamb_ref.score(row, dice)
            if core != ref:
                neslaganja.append(
                    f"  redak {row} ({yamb_ref.IMENA_REDAKA[row]}), kockice {list(dice)}: "
                    f"_core {core}, referenca {ref}"
                )
    if neslaganja:
        pytest.fail(
            f"{len(neslaganja)} od {6**5 * 14} usporedbi se razlikuje; prvih 20:\n"
            + "\n".join(neslaganja[:20])
        )


def test_rules_version() -> None:
    assert SCORING_CASES["rules_version"] == yamb_ref.RULES_VERSION == yamb_env.RULES_VERSION


@pytest.mark.parametrize("case", SCORING_CASES["score_cases"], ids=lambda c: c["id"])
def test_tablica_bodovanja(case: dict[str, Any]) -> None:
    row, dice = case["row"], case["dice"]
    dobiveno = {"_core": _core.score(row, dice), "referenca": yamb_ref.score(row, dice)}
    assert dobiveno == {"_core": case["expected"], "referenca": case["expected"]}, (
        f"{case['id']} ({case['source']}): redak {row}, kockice {dice}"
    )


def rubni_slucajevi() -> Iterator[tuple[list[int], int, int]]:
    """Rubni slučajevi iz data-model.md §Row: (kockice, redak, bodovi)."""
    yield [6, 6, 5, 5, 5], yamb_ref.TWO_PAIRS, 32
    yield [6, 6, 5, 5, 5], yamb_ref.TRIPS, 35
    yield [6, 6, 5, 5, 5], yamb_ref.FULL, 67
    for v in range(1, 7):
        pet = [v] * 5
        yield pet, yamb_ref.TRIPS, 3 * v + 20
        yield pet, yamb_ref.POKER, 4 * v + 50
        yield pet, yamb_ref.YAMB, 5 * v + 60
        yield pet, yamb_ref.FULL, 0
        yield pet, yamb_ref.TWO_PAIRS, 0
        for w in range(1, 7):
            if w != v:
                cetiri = [v, v, v, v, w]
                yield cetiri, yamb_ref.TWO_PAIRS, 0
                yield cetiri, yamb_ref.FULL, 0
                yield cetiri, yamb_ref.TRIPS, 3 * v + 20
                yield cetiri, yamb_ref.POKER, 4 * v + 50
                yield cetiri, yamb_ref.YAMB, 0
    yield [1, 2, 3, 4, 5], yamb_ref.STRAIGHT, 45
    yield [2, 3, 4, 5, 6], yamb_ref.STRAIGHT, 50


@pytest.mark.parametrize(
    ("dice", "row", "ocekivano"),
    list(rubni_slucajevi()),
    ids=lambda x: "".join(map(str, x)) if isinstance(x, list) else str(x),
)
def test_rubni_slucajevi(dice: list[int], row: int, ocekivano: int) -> None:
    for poredak in (dice, dice[::-1]):
        dobiveno = {"_core": _core.score(row, poredak), "referenca": yamb_ref.score(row, poredak)}
        assert dobiveno == {"_core": ocekivano, "referenca": ocekivano}, (
            f"redak {row} ({yamb_ref.IMENA_REDAKA[row]}), kockice {poredak}"
        )


# --- zbrojevi stupca ---

POLJA_ZBROJA = ["upper", "bonus", "middle", "lower", "total"]


@pytest.mark.parametrize("case", SCORING_CASES["column_cases"], ids=lambda c: c["id"])
@pytest.mark.parametrize("col", range(4))
def test_tablica_zbrojeva(case: dict[str, Any], col: int) -> None:
    board = np.full((4, 14), -1, dtype=np.int16)
    board[col] = case["column"]
    ocekivano = np.zeros((4, 5), dtype=np.int32)
    ocekivano[col] = [case["expected"][k] for k in POLJA_ZBROJA]
    for ime, totals in [
        ("_core", _core.column_totals(board)),
        ("referenca", yamb_ref.column_totals(board)),
    ]:
        assert totals.tolist() == ocekivano.tolist(), (
            f"{case['id']} ({case['source']}) u stupcu {col}, {ime}"
        )


def provjeri_zbrojeve(p: Partija) -> None:
    board = p.game.board()
    svi = {
        "Game.column_totals()": p.game.column_totals(),
        "_core.column_totals(board)": _core.column_totals(board),
        "yamb_ref.column_totals(board)": yamb_ref.column_totals(board),
    }
    vrijednosti = {ime: t.tolist() for ime, t in svi.items()}
    if len({str(v) for v in vrijednosti.values()}) != 1:
        pytest.fail(
            f"zbrojevi stupca se razlikuju ({', '.join(POLJA_ZBROJA)} po stupcu)\n{p.opis()}\n"
            + "\n".join(f"  {ime}: {v}" for ime, v in vrijednosti.items())
        )
    zbroj = int(svi["yamb_ref.column_totals(board)"][:, 4].sum())
    if p.game.total() != zbroj:
        pytest.fail(f"Game.total() = {p.game.total()}, zbroj stupaca = {zbroj}\n{p.opis()}")


def test_zbrojevi_partija_i_medjustanja() -> None:
    medjustanja = zavrsene = 0
    for i in itertools.count():
        for p in Partija(i, nasumicna).stanja():
            provjeri_zbrojeve(p)
            if p.done:
                zavrsene += 1
            else:
                medjustanja += 1
        if medjustanja >= 10_000:
            break
    assert zavrsene == i + 1


def test_zbrojevi_nasumicne_ploce() -> None:
    """Nasumična igra rijetko dosegne bonus, pa se zbrojevi provjeravaju i na pločama
    s dostižnim vrijednostima polja biranima jednoliko."""
    bacanja = list(itertools.product(range(1, 7), repeat=5))
    dostizne = [sorted({yamb_ref.score(r, d) for d in bacanja}) for r in range(14)]
    rng = random.Random(BASE_SEED)
    s_bonusom = sa_srednjim = 0
    for n in range(10_000):
        board = np.array(
            [
                [-1 if rng.random() < 0.25 else rng.choice(dostizne[r]) for r in range(14)]
                for _ in range(4)
            ],
            dtype=np.int16,
        )
        core, ref = _core.column_totals(board), yamb_ref.column_totals(board)
        if not np.array_equal(core, ref):
            pytest.fail(
                f"ploča {n} (random.Random({BASE_SEED})):\n{board.tolist()}\n"
                f"_core:     {core.tolist()}\nreferenca: {ref.tolist()}"
            )
        s_bonusom += int((ref[:, 1] > 0).sum())
        sa_srednjim += int((ref[:, 2] > 0).sum())
    # ploče stvarno pokrivaju bonus i srednji dio
    assert s_bonusom > 1000 and sa_srednjim > 1000


# --- maska dopuštenih poteza ---


def test_maska_100k_stanja() -> None:
    vidjeno = {"najava": 0, "bacanje 3": 0, "kraj": 0, "sort_dice": 0, "bez sort_dice": 0}
    for p in itertools.islice(sva_stanja(nasumicna), 100_000):
        obs = provjeri_masku(p)
        vidjeno["najava"] += int(obs["announced"]) >= 0
        vidjeno["bacanje 3"] += int(obs["roll"]) == 3
        vidjeno["kraj"] += p.done
        vidjeno["sort_dice" if p.sort_dice else "bez sort_dice"] += 1
    assert all(n > 0 for n in vidjeno.values()), vidjeno


def test_prisilna_najava() -> None:
    prisilnih = 0
    for i in range(20):
        for p in Partija(i, bez_najave).stanja():
            board = p.game.board()
            obs = p.game.obs_dict()
            prisilna = (
                bool((board[:3] != -1).all())
                and int(obs["roll"]) == 1
                and int(obs["announced"]) == -1
                and not p.done
            )
            if not prisilna:
                provjeri_masku(p)
                continue
            ocekivano = np.zeros(102, dtype=np.bool_)
            for r in np.flatnonzero(board[3] == -1):
                ocekivano[yamb_ref.announce_action(int(r))] = True
            provjeri_masku(p, ocekivano)
            prisilnih += 1
    # zadnjih 14 poteza svake partije počinje prisilnom najavom
    assert prisilnih == 20 * 14


def test_najavljeni_redak() -> None:
    s_najavom = 0
    for i in range(20):
        for p in Partija(i, najavljuj).stanja():
            obs = p.game.obs_dict()
            r, roll = int(obs["announced"]), int(obs["roll"])
            if r < 0:
                provjeri_masku(p)
                continue
            ocekivano = np.zeros(102, dtype=np.bool_)
            ocekivano[yamb_ref.write_action(yamb_ref.ANNOUNCE, r)] = True
            ocekivano[1:32] = roll < 3
            provjeri_masku(p, ocekivano)
            s_najavom += 1
    assert s_najavom >= 20 * 14


def test_cijela_partija_seed_42() -> None:
    """Kriterij ENV-01: `_core.Game(42, True, "dense")` odigra 56 upisa samo dopuštenim
    akcijama, a `total()` je konačni rezultat."""
    g = _core.Game(42, True, "dense")
    rng = random.Random(42)
    upisa = nagrada = 0
    done = False
    while not done:
        a = nasumicna(rng, g.legal_mask())
        reward, done = g.step(a)
        nagrada += reward
        upisa += 32 <= a <= 87
    board = g.board()
    assert upisa == 56
    assert (board != -1).all()
    assert not g.legal_mask().any()
    assert g.total() == yamb_ref.total(board) == nagrada
