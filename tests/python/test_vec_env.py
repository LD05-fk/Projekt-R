"""Integracijski testovi vektoriziranog okružja (ENV-04-TEST)."""

from typing import Any

import numpy as np
import pytest

from yamb_env import YambEnv, YambVecEnv
from yamb_env.errors import IllegalActionError, InvalidActionError, InvalidConfigError
from yamb_env.seeding import game_seed

BASE_SEED = 7
SEED = 20261019


def _kontekst(i: int, korak: int, seed: int) -> str:
    return f"mjesto i={i}, korak={korak}, seed={seed}"


def _provjeri_opazanje(batch: Any, pojedinacno: Any, i: int, kontekst: str) -> None:
    if isinstance(pojedinacno, dict):
        assert batch.keys() == pojedinacno.keys(), kontekst
        for polje, vrijednost in pojedinacno.items():
            if not np.array_equal(batch[polje][i], vrijednost):
                np.testing.assert_array_equal(batch[polje][i], vrijednost, err_msg=kontekst)
    elif not np.array_equal(batch[i], pojedinacno):
        np.testing.assert_array_equal(batch[i], pojedinacno, err_msg=kontekst)


@pytest.mark.parametrize("obs_mode", ["dict", "flat"])
@pytest.mark.parametrize("sort_dice", [True, False])
def test_ekvivalencija_i_same_step_autoreset(obs_mode: str, sort_dice: bool) -> None:
    n = 64
    vec = YambVecEnv(n, obs_mode=obs_mode, sort_dice=sort_dice)
    reference = [YambEnv(obs_mode=obs_mode, sort_dice=sort_dice) for _ in range(n)]
    rng = np.random.default_rng(1)
    indeksi = list(range(n))
    obs, info = vec.reset(seed=BASE_SEED)
    for i, env in enumerate(reference):
        seed = game_seed(BASE_SEED, i)
        ocekivano, ref_info = env.reset(seed=seed)
        kontekst = _kontekst(i, 0, seed)
        _provjeri_opazanje(obs, ocekivano, i, kontekst)
        np.testing.assert_array_equal(
            info["action_mask"][i], ref_info["action_mask"], err_msg=kontekst
        )

    for korak in range(1, 301):
        akcije = [int(rng.choice(np.flatnonzero(env.action_masks()))) for env in reference]
        obs, rewards, terminated, truncated, info = vec.step(akcije)
        maske = vec.action_masks()
        for i, (env, akcija) in enumerate(zip(reference, akcije, strict=True)):
            zavrsno, reward, gotovo, prekinuto, ref_info = env.step(akcija)
            seed = game_seed(BASE_SEED, indeksi[i])
            kontekst = _kontekst(i, korak, seed)

            assert rewards[i] == reward, kontekst
            assert terminated[i] == gotovo, kontekst
            assert truncated[i] == prekinuto, kontekst
            assert info["_final_obs"][i] == gotovo, kontekst
            assert info["_final_info"][i] == gotovo, kontekst

            ocekivano = zavrsno
            if gotovo:
                epizoda = ref_info["episode"]
                _provjeri_opazanje(info["final_obs"], zavrsno, i, kontekst)
                for polje in (
                    "total",
                    "upper_bonus_count",
                    "zero_count",
                    "announce_success",
                    "seed",
                ):
                    assert info["final_info"][polje][i] == epizoda[polje], f"{kontekst}, {polje}"
                np.testing.assert_array_equal(
                    info["episode_cells"][i], epizoda["cells"], err_msg=kontekst
                )
                indeksi[i] += n
                novi_seed = game_seed(BASE_SEED, indeksi[i])
                ocekivano, ref_info = env.reset(seed=novi_seed)
                kontekst = _kontekst(i, korak, novi_seed)
            else:
                assert (info["episode_cells"][i] == -1).all(), kontekst

            _provjeri_opazanje(obs, ocekivano, i, kontekst)
            for maska in (info["action_mask"][i], maske[i]):
                assert np.array_equal(maska, ref_info["action_mask"]), kontekst

    assert all(indeks >= n for indeks in indeksi), "svako mjesto mora proći kroz autoreset"


def test_reset_bez_seeda_i_s_fiksnim_seedom() -> None:
    env = YambVecEnv(4096, obs_mode="flat", num_threads=1)
    prvi, _ = env.reset(seed=None)
    drugi, _ = env.reset(seed=None)
    assert not np.array_equal(prvi, drugi)

    prvi, prvi_info = env.reset(seed=5)
    drugi, drugi_info = env.reset(seed=5)
    np.testing.assert_array_equal(prvi, drugi)
    np.testing.assert_array_equal(prvi_info["action_mask"], drugi_info["action_mask"])


def test_zbroj_dense_nagrada_izmedu_autoreseta() -> None:
    n = 4096
    env = YambVecEnv(n, reward_mode="dense", num_threads=1)
    env.reset(seed=SEED)
    zbroj = np.zeros(n, dtype=np.float64)
    zavrsene = np.zeros(n, dtype=np.int64)

    for korak in range(1, 1001):
        _, rewards, terminated, _, info = env.step(env.sample_legal_actions())
        zbroj += rewards
        total = info["final_info"]["total"]
        razlike = np.flatnonzero(terminated & (zbroj != total))
        if razlike.size:
            i = int(razlike[0])
            kontekst = _kontekst(i, korak, game_seed(SEED, i + int(zavrsene[i]) * n))
            pytest.fail(f"{kontekst}, zbroj nagrada={zbroj[i]}, total={total[i]}")
        zbroj[terminated] = 0
        zavrsene += terminated
        if (zavrsene >= 2).all():
            break
    else:
        i = int(np.flatnonzero(zavrsene < 2)[0])
        kontekst = _kontekst(i, korak, game_seed(SEED, i + int(zavrsene[i]) * n))
        pytest.fail(f"{kontekst}, završene partije={zavrsene[i]}")


@pytest.mark.parametrize("greska", ["oblik", "dtype", "raspon", "nedopustena"])
def test_neispravan_korak_ne_mijenja_nijednu_partiju(greska: str) -> None:
    n, i = 64, 17
    indeksi = np.arange(n)
    env = YambVecEnv(n, obs_mode="flat", num_threads=1, copy=False)
    kontrola = YambVecEnv(n, obs_mode="flat", num_threads=1)
    pogled, info = env.reset(seed=SEED)
    kontrola.reset(seed=SEED)
    prije = pogled.copy()
    akcije = env.sample_legal_actions()
    _provjeri_bajtove(akcije, kontrola.sample_legal_actions(), indeksi, 1, "actions")
    np.testing.assert_array_equal(info["action_mask"][indeksi, akcije], True)

    if greska == "nedopustena":
        neispravne = akcije.copy()
        neispravne[i] = 0
        with pytest.raises(IllegalActionError) as iznimka:
            env.step(neispravne)
        assert iznimka.value.index == i, _kontekst(i, 1, game_seed(SEED, i))
    else:
        if greska == "oblik":
            neispravne = np.append(akcije, akcije[0])
        elif greska == "dtype":
            neispravne = akcije.astype(np.float32)
        else:
            neispravne = akcije.copy()
            neispravne[i] = 102
        with pytest.raises(InvalidActionError):
            env.step(neispravne)

    _provjeri_bajtove(pogled, prije, indeksi, 1, "obs nakon neispravnog koraka")
    _provjeri_bajtove(
        env.action_masks(), info["action_mask"], indeksi, 1, "action_mask nakon neispravnog koraka"
    )
    izlaz = env.step(akcije)
    ocekivano = kontrola.step(akcije)
    polja = ("obs", "rewards", "terminated", "truncated", "info")
    for polje, prvi, drugi in zip(polja, izlaz, ocekivano, strict=True):
        _provjeri_bajtove(prvi, drugi, indeksi, 1, polje)
    _provjeri_bajtove(
        env.sample_legal_actions(), kontrola.sample_legal_actions(), indeksi, 2, "actions"
    )


def _provjeri_bajtove(prvi: Any, drugi: Any, indeksi: np.ndarray, korak: int, polje: str) -> None:
    if isinstance(prvi, dict):
        assert prvi.keys() == drugi.keys(), f"korak={korak}, base_seed={SEED}, polje={polje}"
        for kljuc in prvi:
            _provjeri_bajtove(prvi[kljuc], drugi[kljuc], indeksi, korak, f"{polje}.{kljuc}")
        return

    kontekst = f"korak={korak}, base_seed={SEED}, polje={polje}"
    assert prvi.dtype == drugi.dtype, kontekst
    assert prvi.shape == drugi.shape, kontekst
    if prvi.tobytes() != drugi.tobytes():
        for i in range(len(indeksi)):
            if prvi[i].tobytes() != drugi[i].tobytes():
                mjesto = _kontekst(i, korak, game_seed(SEED, int(indeksi[i])))
                pytest.fail(f"{mjesto}, {polje}: {prvi[i]!r} != {drugi[i]!r} (bajtovi)")


def test_izlazi_su_bajt_identicni_za_razlicit_broj_dretvi() -> None:
    n = 64
    jedna = YambVecEnv(n, num_threads=1)
    sve = YambVecEnv(n, num_threads=0)
    indeksi = np.arange(n)
    obs1, info1 = jedna.reset(seed=SEED)
    obs0, info0 = sve.reset(seed=SEED)
    _provjeri_bajtove(obs1, obs0, indeksi, 0, "obs")
    _provjeri_bajtove(info1, info0, indeksi, 0, "info")

    polja = ("obs", "rewards", "terminated", "truncated", "info")
    for korak in range(1, 1001):
        akcije1 = jedna.sample_legal_actions()
        akcije0 = sve.sample_legal_actions()
        _provjeri_bajtove(akcije1, akcije0, indeksi, korak, "actions")
        izlaz1 = jedna.step(akcije1)
        izlaz0 = sve.step(akcije0)
        for polje, prvi, drugi in zip(polja, izlaz1, izlaz0, strict=True):
            _provjeri_bajtove(prvi, drugi, indeksi, korak, polje)
        indeksi[izlaz1[2]] += n


@pytest.mark.parametrize("copy", [True, False])
def test_opazanje_je_kopija_ili_zivi_pogled(copy: bool) -> None:
    env = YambVecEnv(4, obs_mode="flat", num_threads=1, copy=copy)
    kontrola = YambVecEnv(4, obs_mode="flat", num_threads=1)
    prvo, _ = env.reset(seed=SEED)
    pocetno, _ = kontrola.reset(seed=SEED)
    akcije = env.sample_legal_actions()

    if copy:
        prvo.fill(-1)
    izlaz = env.step(akcije)
    np.testing.assert_equal(izlaz, kontrola.step(akcije))
    if copy:
        np.testing.assert_array_equal(prvo, -1)
        opazanje = izlaz[0]
        kopija = opazanje.copy()
        env.step(env.sample_legal_actions())
        np.testing.assert_array_equal(opazanje, kopija)
    else:
        assert not np.array_equal(prvo, pocetno)
        np.testing.assert_array_equal(prvo, izlaz[0])


def test_4096_partija_kroz_1000_dopustenih_koraka() -> None:
    n = 4096
    env = YambVecEnv(n, num_threads=1)
    env.reset(seed=SEED)
    mjesta = np.arange(n)
    indeksi = mjesta.copy()

    for korak in range(1, 1001):
        maske = env.action_masks()
        akcije = env.sample_legal_actions()
        u_rasponu = akcije < maske.shape[1]
        dopustene = u_rasponu & maske[mjesta, np.where(u_rasponu, akcije, 0)]
        neispravne = np.flatnonzero(~dopustene)
        if neispravne.size:
            i = int(neispravne[0])
            kontekst = _kontekst(i, korak, game_seed(SEED, int(indeksi[i])))
            pytest.fail(f"{kontekst}, uzorkovana nedopuštena akcija {akcije[i]}")
        _, _, terminated, _, _ = env.step(akcije)
        indeksi[terminated] += n


@pytest.mark.parametrize(
    ("n", "postavke"), [(0, {}), (4, {"obs_mode": "x"}), (4, {"reward_mode": "x"})]
)
def test_neispravna_konfiguracija(n: int, postavke: dict[str, Any]) -> None:
    with pytest.raises(InvalidConfigError):
        YambVecEnv(n, **postavke)
