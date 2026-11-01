"""Integracijski testovi `YambEnv` (ENV-03-TEST): Gymnasium sučelje, determinizam, nagrade,
greške, prikaz i 10 000 nasumičnih partija.

Partija i ima seed `game_seed(20261019, i)` (konvencija iz CORE-06), a nasumična politika bira
jednoliko iz `np.flatnonzero(info["action_mask"])` generatorom `np.random.default_rng`, pa su
svi testovi deterministički. Rezultati se provjeravaju prema neovisnoj referenci
`tests/reference/yamb_ref.py`. Poruka pada sadrži indeks partije, seed, postavke, korak i
odigrane akcije kao heks niz (za `Replay`).
"""

import contextlib
import io
import itertools
import warnings
from collections.abc import Callable, Iterator
from typing import Any

import gymnasium
import numpy as np
import pytest
from gymnasium.utils.env_checker import check_env

import yamb_env
import yamb_ref
from yamb_env import _core, errors, scoring
from yamb_env.env import YambEnv
from yamb_env.render import RETCI, STUPCI, render_state
from yamb_env.seeding import game_seed

BASE_SEED = 20261019
WRITE = range(32, 88)
ANNOUNCE = range(88, 102)
DICE_FLAT = slice(112, 142)  # kockice u flat opažanju: 5 × one-hot 6 (data-model.md)


def seed_partije(i: int) -> int:
    return game_seed(BASE_SEED, i)


def opis(i: int, env: YambEnv, akcije: list[int]) -> str:
    """Sve što treba za ponavljanje partije: seed, postavke i akcije (heks, kao za `Replay`)."""
    return (
        f"partija i={i}: seed={seed_partije(i)}, sort_dice={env.sort_dice}, "
        f"obs_mode={env.obs_mode!r}, reward_mode={env.reward_mode!r}, korak {len(akcije)}\n"
        f"akcije (heks): {bytes(akcije).hex()}"
    )


Politika = Callable[[np.random.Generator, Any, dict[str, Any]], int]


def nasumicna(rng: np.random.Generator, obs: Any, info: dict[str, Any]) -> int:
    dopustene = np.flatnonzero(info["action_mask"])
    return int(dopustene[rng.integers(len(dopustene))])


def gornja(rng: np.random.Generator, obs: Any, info: dict[str, Any]) -> int:
    """Lovi gornji dio (kao u ENV-02-TEST): drži kockice vrijednosti koju još smije upisati
    gore, a upisuje u gornji redak s najviše bodova. Nasumična igra gotovo nikad ne dobije
    bonus, ova dobije u većini partija. Treba `obs_mode="dict"`."""
    maska, dice = info["action_mask"], obs["dice"].tolist()
    upisi = [a for a in WRITE if maska[a] and (a - 32) % 14 <= 5]
    if not upisi:
        return nasumicna(rng, obs, info)
    vrijednosti = {(a - 32) % 14 + 1 for a in upisi}
    cilj = max(vrijednosti, key=lambda v: (dice.count(v), v))
    baci = sum(1 << i for i, d in enumerate(dice) if d != cilj)
    if baci and maska[baci]:
        return baci
    return max(upisi, key=lambda a: dice.count((a - 32) % 14 + 1) * ((a - 32) % 14 + 1))


def koraci(
    env: YambEnv, seed: int, rng: np.random.Generator, politika: Politika = nasumicna
) -> Iterator[tuple[int, Any, float, bool, dict[str, Any]]]:
    """Igra partiju dopuštenim akcijama politike; daje (akcija, obs, nagrada, kraj, info)."""
    obs, info = env.reset(seed=seed)
    gotovo = False
    while not gotovo:
        a = politika(rng, obs, info)
        obs, r, gotovo, truncated, info = env.step(a)
        assert truncated is False
        yield a, obs, r, gotovo, info


def prva_dopustena(env: YambEnv, seed: int) -> tuple[list[Any], list[float], dict[str, Any]]:
    """Partija u kojoj se uvijek igra prva dopuštena akcija; vraća opažanja, nagrade i episode."""
    obs, info = env.reset(seed=seed)
    opazanja, nagrade = [obs], []
    gotovo = False
    while not gotovo:
        a = int(np.flatnonzero(info["action_mask"])[0])
        obs, r, gotovo, _, info = env.step(a)
        opazanja.append(obs)
        nagrade.append(r)
    return opazanja, nagrade, info["episode"]


def jednako(a: Any, b: Any) -> bool:
    """Točna jednakost opažanja ili `info["episode"]` (dict, NumPy polja, skalari, bytes)."""
    if isinstance(a, dict):
        return a.keys() == b.keys() and all(jednako(a[k], b[k]) for k in a)
    if isinstance(a, tuple):
        return len(a) == len(b) and all(jednako(x, y) for x, y in zip(a, b, strict=True))
    if isinstance(a, np.ndarray):
        return a.dtype == b.dtype and np.array_equal(a, b)
    return type(a) is type(b) and bool(a == b)


def kockice(obs: Any) -> list[int]:
    if isinstance(obs, dict):
        return [int(d) for d in obs["dice"]]
    return [int(d) + 1 for d in obs[DICE_FLAT].reshape(5, 6).argmax(axis=1)]


class NajmanjaDopustena(gymnasium.spaces.Discrete):
    """`Discrete(102)` čiji `sample()` bez maske vraća najmanju dopuštenu akciju okružja."""

    def __init__(self, env: YambEnv) -> None:
        super().__init__(102)
        self.env = env

    def sample(self, mask: Any = None, probability: Any = None) -> np.int64:
        if mask is None and probability is None:
            return np.int64(np.flatnonzero(self.env.action_masks())[0])
        return super().sample(mask, probability)


def kraj_partije(env: YambEnv, seed: int) -> dict[str, Any]:
    *_, (_, _, _, gotovo, info) = koraci(env, seed, np.random.default_rng(seed % 2**32))
    assert gotovo
    return info


# --- Gymnasium sučelje ---


@pytest.mark.parametrize(
    ("obs_mode", "reward_mode", "sort_dice"),
    list(itertools.product(["dict", "flat"], ["dense", "sparse"], [True, False])),
)
def test_check_env(obs_mode: str, reward_mode: str, sort_dice: bool) -> None:
    # preko gymnasium.make, da okružje ima `spec`: tek tada check_env provjerava determinizam
    # reset(seed) / reset() i prikaz u svim render_modes (inače samo upozori da ne može)
    env = gymnasium.make(
        "Yamb-v1", obs_mode=obs_mode, reward_mode=reward_mode, sort_dice=sort_dice
    ).unwrapped
    assert isinstance(env, YambEnv)
    # check_env igra step(action_space.sample()) bez maske (u Gymnasiumu 1.4.0 četiri uzorka),
    # a nedopuštena akcija baca IllegalActionError (D25). Prostor akcija zato vraća najmanju
    # dopuštenu akciju: u 1. i 2. bacanju to je REROLL(1), dopušten i u početnom stanju, u koje
    # check_step_determinism akciju igra nakon reset(seed=123) iako ju je uzorkovao prije
    env.action_space = NajmanjaDopustena(env)
    with warnings.catch_warnings(), contextlib.redirect_stdout(io.StringIO()):
        warnings.simplefilter("error")  # svako upozorenje check_env-a je pad
        check_env(env)


def test_make_flat() -> None:
    env = gymnasium.make("Yamb-v1", obs_mode="flat")
    assert isinstance(env.unwrapped, YambEnv)
    assert env.unwrapped.obs_mode == "flat"
    obs, _ = env.reset(seed=1)
    assert obs.shape == (164,) and obs.dtype == np.float32


PRIMJER = """
import numpy as np, yamb_env
env = yamb_env.YambEnv()
obs, info = env.reset(seed=42)
done = False
while not done:
    a = np.flatnonzero(info["action_mask"])[0]
    obs, r, done, _, info = env.step(int(a))
print(info["episode"]["total"])
"""


def test_primjer_iz_api() -> None:
    # api/env.md §Primjer, doslovno
    imena: dict[str, Any] = {}
    ispis = io.StringIO()
    with contextlib.redirect_stdout(ispis):
        exec(PRIMJER, imena)
    cells = imena["info"]["episode"]["cells"]
    assert ispis.getvalue() == f"{yamb_ref.total(cells.tolist())}\n"


# --- determinizam ---


@pytest.mark.parametrize(
    ("obs_mode", "sort_dice"), list(itertools.product(["dict", "flat"], [True, False]))
)
def test_isti_seed_ista_partija(obs_mode: str, sort_dice: bool) -> None:
    env = YambEnv(obs_mode=obs_mode, sort_dice=sort_dice)
    prva = prva_dopustena(env, 42)
    # ista instanca nakon reset() i nova instanca
    for druga in (
        prva_dopustena(env, 42),
        prva_dopustena(YambEnv(obs_mode=obs_mode, sort_dice=sort_dice), 42),
    ):
        opazanja, nagrade, episode = druga
        assert len(opazanja) == len(prva[0])
        for k, (o1, o2) in enumerate(zip(prva[0], opazanja, strict=True)):
            assert jednako(o1, o2), f"opažanje {k} se razlikuje"
        assert nagrade == prva[1]
        assert jednako(episode, prva[2])


def test_reset_bez_seeda_nastavlja_iz_seeda() -> None:
    env = YambEnv()
    env.reset(seed=7)
    obs1, info1 = env.reset()
    env.reset(seed=7)
    obs2, info2 = env.reset()
    assert info1["seed"] == info2["seed"]
    assert jednako(obs1, obs2)
    # bez ijednog seeda svaka nova instanca dobije drugu partiju
    assert len({YambEnv().reset()[1]["seed"] for _ in range(10)}) == 10


def test_razliciti_seedovi_razlicite_kockice() -> None:
    env = YambEnv()
    razliciti = 0
    for i in range(100):
        k1 = env.reset(seed=seed_partije(2 * i))[0]["dice"]
        k2 = env.reset(seed=seed_partije(2 * i + 1))[0]["dice"]
        razliciti += not np.array_equal(k1, k2)
    # dovoljan je jedan par; isti multiskup prvog bacanja ima vjerojatnost < 2 %, pa > 90
    # hvata i seed koji utječe na samo dio kockica
    assert razliciti > 90


# --- nagrade i 10 000 partija ---


def test_dense_1000_partija() -> None:
    env = YambEnv(reward_mode="dense")
    rng = np.random.default_rng(0)
    for i in range(1000):
        partija = list(koraci(env, seed_partije(i), rng))
        akcije = [k[0] for k in partija]
        nagrade = [k[2] for k in partija]
        info = partija[-1][4]
        ep = info["episode"]
        referenca = int(yamb_ref.column_totals(ep["cells"].tolist())[:, 4].sum())
        assert sum(nagrade) == ep["total"] == referenca == info["total"], opis(i, env, akcije)


@pytest.mark.parametrize("sort_dice", [True, False])
def test_sparse_nagrada_samo_na_kraju(sort_dice: bool) -> None:
    env = YambEnv(reward_mode="sparse", sort_dice=sort_dice)
    rng = np.random.default_rng(1)
    for i in range(100):
        partija = list(koraci(env, seed_partije(i), rng))
        akcije = [k[0] for k in partija]
        nagrade = [k[2] for k in partija]
        info = partija[-1][4]
        assert all(r == 0.0 for r in nagrade[:-1]), opis(i, env, akcije)
        assert (
            nagrade[-1]
            == info["episode"]["total"]
            == yamb_ref.total(info["episode"]["cells"].tolist())
        ), opis(i, env, akcije)


def provjeri_partiju(
    env: YambEnv,
    seed: int,
    rng: np.random.Generator,
    akcije: list[int],
    politika: Politika = nasumicna,
) -> dict[str, Any]:
    """Jedna partija: `episode` samo na kraju, 56 upisa; `cells` i brojači iz tijeka partije
    (kockice prije svakog upisa i `yamb_ref.score`), neovisno o `cells`; vraća episode."""
    prije: list[Any] = []  # opažanje prije svake akcije

    def biljezi(rng: np.random.Generator, obs: Any, info: dict[str, Any]) -> int:
        prije.append(obs)
        return politika(rng, obs, info)

    for a, _, _, gotovo, info in koraci(env, seed, rng, biljezi):
        akcije.append(a)
        assert ("episode" in info) == gotovo
    ep = info["episode"]
    assert ep["actions"] == bytes(akcije)
    assert ep["seed"] == seed
    assert sum(1 for a in akcije if a in WRITE) == 56

    ocekivano = np.full((4, 14), -1, dtype=np.int16)
    nule = uspjesne = 0
    najavljen = None
    for a, obs in zip(akcije, prije, strict=True):
        if a in ANNOUNCE:
            najavljen = a - 88
        elif a in WRITE:
            col, row = divmod(a - 32, 14)
            bodovi = yamb_ref.score(row, kockice(obs))
            ocekivano[col, row] = bodovi
            nule += bodovi == 0
            if col == 3:
                # u stupac najave upisuje se samo najavljeni redak, odmah nakon najave
                assert row == najavljen
                uspjesne += bodovi > 0
            najavljen = None
    assert (ocekivano >= 0).all(), "nisu upisana sva 56 polja"
    assert np.array_equal(ep["cells"], ocekivano)
    z = yamb_ref.column_totals(ocekivano.tolist())
    assert ep["total"] == int(z[:, 4].sum())
    assert ep["upper_bonus_count"] == sum(1 for c in range(4) if z[c, 1] == 30)
    assert ep["zero_count"] == nule
    assert ep["announce_success"] == uspjesne
    return ep


def test_10000_nasumicnih_partija() -> None:
    # sve četiri kombinacije sort_dice × obs_mode, svaka na četvrtini partija
    okruzja = [YambEnv(sort_dice=s, obs_mode=m) for s in (True, False) for m in ("dict", "flat")]
    rng = np.random.default_rng(0)
    for i in range(10_000):
        env = okruzja[i % 4]
        akcije: list[int] = []
        try:
            provjeri_partiju(env, seed_partije(i), rng, akcije)
        except Exception as e:
            raise AssertionError(f"{type(e).__name__}: {e}\n{opis(i, env, akcije)}") from e


def test_brojaci_s_bonusom() -> None:
    # nasumična igra nikad ne dobije bonus, pa upper_bonus_count = 0 ne bi pao u testu iznad
    env = YambEnv()
    rng = np.random.default_rng(6)
    bonusi = []
    for i in range(500):
        akcije: list[int] = []
        try:
            ep = provjeri_partiju(env, seed_partije(i), rng, akcije, gornja)
        except Exception as e:
            raise AssertionError(f"{type(e).__name__}: {e}\n{opis(i, env, akcije)}") from e
        bonusi.append(ep["upper_bonus_count"])
    # partije stvarno imaju 0, 1 i 2+ bonusa
    assert {0, 1, 2} <= set(bonusi), sorted(set(bonusi))


# --- greške ---


@pytest.mark.parametrize("sort_dice", [True, False])
def test_nedopustena_akcija_ne_mijenja_stanje(sort_dice: bool) -> None:
    # okružje A prije svakog poteza pokuša nedopuštenu akciju, B ne; ako pokušaj ne mijenja
    # stanje, obje partije su do kraja identične (opažanja, nagrade, info, snimka)
    a_env, b_env = YambEnv(sort_dice=sort_dice), YambEnv(sort_dice=sort_dice)
    rng = np.random.default_rng(2)
    for i in range(20):
        _, info_a = a_env.reset(seed=seed_partije(i))
        _, info_b = b_env.reset(seed=seed_partije(i))
        akcije: list[int] = []
        gotovo = False
        while not gotovo:
            maska = a_env.action_masks()
            nedopustene = np.flatnonzero(~maska)
            losa = int(nedopustene[rng.integers(len(nedopustene))])
            with pytest.raises(errors.IllegalActionError) as e:
                a_env.step(losa)
            assert e.value.code == "ILLEGAL_ACTION"
            assert np.array_equal(a_env.action_masks(), maska), opis(i, a_env, akcije)

            dopustene = np.flatnonzero(maska)
            a = int(dopustene[rng.integers(len(dopustene))])
            akcije.append(a)
            obs_a, r_a, gotovo, _, info_a = a_env.step(a)
            obs_b, r_b, _, _, info_b = b_env.step(a)
            assert jednako(obs_a, obs_b) and r_a == r_b, opis(i, a_env, akcije)
            assert jednako(info_a, info_b), opis(i, a_env, akcije)


@pytest.mark.parametrize("a", [-1, 102, 3.5, "5"])
def test_kriva_akcija(a: Any) -> None:
    env = YambEnv()
    obs, info = env.reset(seed=42)
    with pytest.raises(errors.InvalidActionError) as e:
        env.step(a)
    assert e.value.code == "INVALID_ACTION"
    assert np.array_equal(env.action_masks(), info["action_mask"])
    # stanje isto: prva dopuštena akcija daje isto što i u netaknutoj partiji
    a0 = int(np.flatnonzero(info["action_mask"])[0])
    netaknuto = YambEnv()
    netaknuto.reset(seed=42)
    assert jednako(env.step(a0), netaknuto.step(a0))


def test_akcija_nula_nikad_dopustena() -> None:
    env = YambEnv()
    rng = np.random.default_rng(3)
    for _, _, _, gotovo, info in koraci(env, 42, rng):
        if gotovo:
            break
        assert not info["action_mask"][0]
        with pytest.raises(errors.IllegalActionError):
            env.step(0)


def test_korak_nakon_kraja() -> None:
    env = YambEnv()
    info = kraj_partije(env, 42)
    assert not info["action_mask"].any()
    # redoslijed provjera (api/core.md): InvalidAction → GameOver → IllegalAction
    for a in (32, 0, 101):
        with pytest.raises(errors.GameOverError) as e:
            env.step(a)
        assert e.value.code == "GAME_OVER"
    for a in (102, -1):
        with pytest.raises(errors.InvalidActionError):
            env.step(a)
    assert env.action_masks().sum() == 0

    _, info = env.reset()
    a = int(np.flatnonzero(info["action_mask"])[0])
    _, _, gotovo, _, info = env.step(a)
    assert not gotovo and "episode" not in info


@pytest.mark.parametrize(
    "kwargs", [{"reward_mode": "x"}, {"obs_mode": "x"}, {"render_mode": "rgb_array"}]
)
def test_kriva_postavka(kwargs: dict[str, Any]) -> None:
    with pytest.raises(errors.InvalidConfigError) as e:
        YambEnv(**kwargs)
    assert e.value.code == "INVALID_CONFIG"
    # make prije konstrukcije sam upozori na nepoznat render_mode
    with pytest.raises(errors.InvalidConfigError), warnings.catch_warnings():
        warnings.simplefilter("ignore")
        gymnasium.make("Yamb-v1", **kwargs)


# --- prikaz i zbrojevi ---


def provjeri_prikaz(env: YambEnv, obs: dict[str, Any], total: int) -> None:
    tekst = env.render()
    assert isinstance(tekst, str)
    assert tekst == render_state(obs["board"], obs["dice"], int(obs["roll"]), int(obs["announced"]))
    for oznaka in (*RETCI, *STUPCI):
        assert oznaka in tekst
    assert "kockice: " + " ".join(str(int(d)) for d in obs["dice"]) in tekst
    assert f"bacanje {int(obs['roll'])}/3" in tekst
    assert f"UKUPNO: {total}" in tekst


@pytest.mark.parametrize("seed", [1, 42, seed_partije(0)])
def test_render_ansi_pocetak_i_kraj(seed: int) -> None:
    env = YambEnv(render_mode="ansi")
    obs, info = env.reset(seed=seed)
    provjeri_prikaz(env, obs, 0)
    *_, (_, obs, _, _, info) = koraci(env, seed, np.random.default_rng(4))
    assert (obs["board"] >= 0).all()
    provjeri_prikaz(env, obs, info["episode"]["total"])


def test_render_ne_ovisi_o_obs_mode() -> None:
    envs = [YambEnv(render_mode="ansi", obs_mode=m) for m in ("dict", "flat")]
    for env in envs:
        env.reset(seed=5)
    prikazi = [envs[0].render()]
    akcije = [a for a, *_ in koraci(YambEnv(), 5, np.random.default_rng(5))]
    for a in akcije:
        tekstovi = []
        for env in envs:
            env.step(a)
            tekstovi.append(env.render())
        assert tekstovi[0] == tekstovi[1]
        prikazi.append(tekstovi[0])
    assert len(set(prikazi)) > 1


def test_column_totals_zavrsenih_partija() -> None:
    env = YambEnv()
    for i in range(200):
        ep = kraj_partije(env, seed_partije(i))["episode"]
        z = scoring.column_totals(ep["cells"])
        assert z.dtype == np.int32 and z.shape == (4, 5)
        assert np.array_equal(z, yamb_ref.column_totals(ep["cells"].tolist())), f"i={i}"
        assert np.array_equal(z, _core.column_totals(ep["cells"]))
        assert int(z[:, 4].sum()) == ep["total"]


def test_registracija_pri_uvozu() -> None:
    assert "Yamb-v1" in gymnasium.registry
    assert gymnasium.registry["Yamb-v1"].entry_point == "yamb_env.env:YambEnv"
    assert yamb_env.YambEnv is YambEnv


@pytest.mark.parametrize("obs_mode_okruzja", ["dict", "flat"])
@pytest.mark.parametrize("trazeni", ["dict", "flat"])
def test_observe_as_jednako_obs_okruzja(obs_mode_okruzja: str, trazeni: str) -> None:
    # isti seed i iste akcije: observe_as(x) mora dati isto što i obs okružja s obs_mode=x
    env = YambEnv(obs_mode=obs_mode_okruzja)
    ref = YambEnv(obs_mode=trazeni)
    env.reset(seed=42)
    ref_obs, ref_info = ref.reset(seed=42)
    assert jednako(env.observe_as(trazeni), ref_obs)
    rng = np.random.default_rng(5)
    for _ in range(30):
        a = int(rng.choice(np.flatnonzero(ref_info["action_mask"])))
        _, _, gotovo, _, _ = env.step(a)
        ref_obs, _, _, _, ref_info = ref.step(a)
        assert jednako(env.observe_as(trazeni), ref_obs)
        if gotovo:
            break


def test_observe_as_flat_oblik() -> None:
    env = YambEnv()
    env.reset(seed=1)
    v = env.observe_as("flat")
    assert v.shape == (164,)
    assert v.dtype == np.float32


def test_observe_as_ne_mijenja_stanje() -> None:
    env = YambEnv()
    obs, _ = env.reset(seed=3)
    env.observe_as("flat")
    assert jednako(env.observe_as("dict"), obs)


@pytest.mark.parametrize("oblik", ["x", "", "Flat", None, 1])
def test_observe_as_nepoznat_oblik(oblik: Any) -> None:
    env = YambEnv()
    env.reset(seed=1)
    with pytest.raises(errors.InvalidConfigError):
        env.observe_as(oblik)


def test_observe_as_prije_reset() -> None:
    with pytest.raises(AssertionError):
        YambEnv().observe_as("dict")
