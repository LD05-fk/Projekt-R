"""Integracijski i statistički testovi ugrađenih botova (BOT-02-TEST)."""

from contextlib import closing
from functools import lru_cache
from math import sqrt
from typing import Any

import numpy as np
import pytest
from numpy.typing import NDArray
from scipy.stats import chi2, ttest_ind

import yamb_ref as ref
from tests.python.cli_helpers import odigraj_bota
from yamb_env import YambVecEnv, _core
from yamb_env.cli.tui.gledanje import Gledanje
from yamb_env.constants import N_ACTIONS, N_ROWS
from yamb_env.errors import InvalidActionError
from yamb_env.players import BatchPlayer, load_player
from yamb_env.seeding import game_seed

BASE_SEED = 20261019
N_PARTIJA = 10_000
N_BATCH = 4096
N_UZORAKA = 1000
PRVI_UPIS = ref.write_action(ref.DOWN, 0)
PRVI_UPIS_NAJAVE = ref.write_action(ref.ANNOUNCE, 0)
PRVA_NAJAVA = ref.announce_action(0)


def _stanje(seed: int, obs: dict[str, Any]) -> str:
    return (
        f"seed={seed}, potez={obs['turn']}, bacanje={obs['roll']}, "
        f"najava={obs['announced']}, kockice={obs['dice']}, ploča={obs['board'].tolist()}"
    )


def _stanje_batch(i: int, indeksi: NDArray[np.int64], obs: dict[str, Any]) -> str:
    return f"mjesto={i}, " + _stanje(
        game_seed(BASE_SEED, int(indeksi[i])), {k: v[i] for k, v in obs.items()}
    )


def _igrac(spec: str, **kwargs: Any) -> BatchPlayer:
    igrac = load_player(spec, **kwargs)
    assert isinstance(igrac, BatchPlayer)
    return igrac


@pytest.mark.sporo
def test_greedy_rust_i_python_na_100000_stanja() -> None:
    greedy = load_player("greedy")
    random = load_player("random", seed=0)
    i = 0
    seed = game_seed(BASE_SEED, i)
    game = _core.Game(seed, True, "dense")

    for korak in range(100_000):
        obs, maska = game.obs_dict(), game.legal_mask()
        rust, python = _core.greedy_action(game), greedy.act(obs, maska)
        assert rust == python, (
            f"korak={korak}, {_stanje(seed, obs)}, "
            f"Rust={ref.opis_akcije(rust)}, Python={ref.opis_akcije(python)}"
        )
        _, gotovo = game.step(random.act(obs, maska))
        if gotovo:
            i += 1
            seed = game_seed(BASE_SEED, i)
            game = _core.Game(seed, True, "dense")


def _batch_nakon_200_koraka() -> tuple[_core.Batch, NDArray[np.int64], NDArray[np.bool_]]:
    batch = _core.Batch(N_BATCH, BASE_SEED, True, "dense", "dict", 2)
    indeksi = np.arange(N_BATCH)
    akcije = np.empty(N_BATCH, dtype=np.uint8)
    for _ in range(200):
        batch.sample_legal_into(akcije)
        batch.step_into(akcije)
        indeksi[batch.terminated] += N_BATCH
    maske = np.empty((N_BATCH, N_ACTIONS), dtype=np.bool_)
    batch.legal_masks_into(maske)
    return batch, indeksi, maske


def test_greedy_rust_i_python_batch() -> None:
    batch, indeksi, maske = _batch_nakon_200_koraka()
    obs = batch.obs_buffers()
    rust = np.empty(N_BATCH, dtype=np.uint8)
    _core.batch_greedy_into(batch, rust)
    python = _igrac("greedy").act_batch(obs, maske)
    razlike = np.flatnonzero(rust != python)
    if razlike.size:
        i = int(razlike[0])
        pytest.fail(
            f"{_stanje_batch(i, indeksi, obs)}, "
            f"Rust={ref.opis_akcije(rust[i])}, Python={ref.opis_akcije(python[i])}"
        )


@pytest.mark.parametrize(
    ("oblik", "dtype"), [((3, 1), np.uint8), ((2,), np.uint8), ((3,), np.int64)]
)
def test_greedy_batch_neispravan_izlaz(oblik: tuple[int, ...], dtype: Any) -> None:
    batch = _core.Batch(3, BASE_SEED, True, "dense", "dict", 1)
    with pytest.raises(InvalidActionError):
        _core.batch_greedy_into(batch, np.empty(oblik, dtype=dtype))


@lru_cache(maxsize=4096)
def _bodovi(retak: int, kockice: tuple[int, ...]) -> int:
    return ref.score(retak, kockice)


@lru_cache(maxsize=32768)
def _zbroj(stupac: tuple[int, ...]) -> int:
    return ref.column_total(stupac)[-1]


def _nagrade(
    akcije: NDArray[np.bool_],
    prvi_indeks: int,
    stupci: tuple[tuple[int, ...], ...],
    kockice: tuple[int, ...],
    *,
    najava: bool,
) -> dict[int, int]:
    nagrade = {}
    for pomak in np.flatnonzero(akcije):
        stupac, r = (ref.ANNOUNCE, int(pomak)) if najava else divmod(int(pomak), N_ROWS)
        prije = stupci[stupac]
        poslije = prije[:r] + (_bodovi(r, kockice),) + prije[r + 1 :]
        nagrade[prvi_indeks + int(pomak)] = _zbroj(poslije) - _zbroj(prije)
    return nagrade


@pytest.mark.sporo
def test_greedy_svi_potezi_prema_neovisnoj_referenci() -> None:
    greedy = _igrac("greedy")
    with closing(YambVecEnv(N_PARTIJA, num_threads=2)) as env:
        obs, info = env.reset(seed=BASE_SEED)
        indeksi = np.arange(N_PARTIJA)
        najavljeni_upisi = np.zeros(N_PARTIJA, dtype=np.int64)
        for korak in range(70):
            maske = info["action_mask"]
            akcije = greedy.act_batch(obs, maske)
            najava = korak >= 42 and (korak - 42) % 2 == 0
            if najava:
                dopustene, pocetak = maske[:, PRVA_NAJAVA:], PRVA_NAJAVA
            else:
                dopustene, pocetak = maske[:, PRVI_UPIS:PRVA_NAJAVA], PRVI_UPIS
            ocekivane_nagrade = np.zeros(N_PARTIJA, dtype=np.int64)
            for i, akcija in enumerate(akcije):
                nagrade = _nagrade(
                    dopustene[i],
                    pocetak,
                    tuple(map(tuple, obs["board"][i].tolist())),
                    tuple(obs["dice"][i].tolist()),
                    najava=najava,
                )
                assert nagrade, f"korak={korak}, {_stanje_batch(i, indeksi, obs)}, {akcija=}"
                # Nagrade su u poretku akcija, pa max zadržava prvi indeks kod izjednačenja.
                ocekivana = max(nagrade, key=nagrade.__getitem__)
                assert akcija == ocekivana, (
                    f"korak={korak}, {_stanje_batch(i, indeksi, obs)}, "
                    f"{akcija=}, {ocekivana=}, {nagrade=}"
                )
                if korak < 42:
                    assert PRVI_UPIS <= akcija < PRVI_UPIS_NAJAVE, (
                        f"{_stanje_batch(i, indeksi, obs)}, {akcija=}"
                    )
                elif najava:
                    assert obs["roll"][i] == 1, f"{_stanje_batch(i, indeksi, obs)}, {akcija=}"
                    najavljeni_upisi[i] = PRVI_UPIS_NAJAVE + akcija - PRVA_NAJAVA
                else:
                    assert akcija == najavljeni_upisi[i], (
                        f"{_stanje_batch(i, indeksi, obs)}, {akcija=}, najava={najavljeni_upisi[i]}"
                    )
                if not najava:
                    ocekivane_nagrade[i] = nagrade[ocekivana]

            prije = obs
            obs, ostvarene_nagrade, gotovo, _, info = env.step(akcije)
            razlike = np.flatnonzero(
                (ostvarene_nagrade != ocekivane_nagrade) | (gotovo != (korak == 69))
            )
            if razlike.size:
                i = int(razlike[0])
                pytest.fail(
                    f"korak={korak}, {_stanje_batch(i, indeksi, prije)}, akcija={akcije[i]}, "
                    f"nagrada={ostvarene_nagrade[i]}, očekivana={ocekivane_nagrade[i]}, "
                    f"gotovo={gotovo[i]}"
                )


def _rezultati_prvih_partija(
    igrac: BatchPlayer,
) -> tuple[NDArray[np.int32], NDArray[np.uint64]]:
    with closing(YambVecEnv(N_PARTIJA, num_threads=2, copy=False)) as env:
        obs, info = env.reset(seed=BASE_SEED)
        zavrsile = np.zeros(N_PARTIJA, dtype=np.bool_)
        bodovi = np.empty(N_PARTIJA, dtype=np.int32)
        seedovi = np.empty(N_PARTIJA, dtype=np.uint64)
        # Na potezu su najviše najava, dva ponovna bacanja i upis.
        for _ in range(4 * 56):
            akcije = igrac.act_batch(obs, info["action_mask"])
            obs, _, gotovo, _, info = env.step(akcije)
            prve = gotovo & ~zavrsile
            bodovi[prve] = info["final_info"]["total"][prve]
            seedovi[prve] = info["final_info"]["seed"][prve]
            zavrsile |= gotovo
            if zavrsile.all():
                return bodovi, seedovi
        i = int(np.flatnonzero(~zavrsile)[0])
        pytest.fail(f"{igrac.name}: nije završio prvu partiju, seed={game_seed(BASE_SEED, i)}")


def test_greedy_pobjeduje_random_na_10000_parova() -> None:
    greedy, greedy_seedovi = _rezultati_prvih_partija(_igrac("greedy"))
    random, random_seedovi = _rezultati_prvih_partija(_igrac("random", seed=0))
    ocekivani_seedovi = np.fromiter((game_seed(BASE_SEED, i) for i in range(N_PARTIJA)), np.uint64)
    np.testing.assert_array_equal(greedy_seedovi, ocekivani_seedovi)
    np.testing.assert_array_equal(random_seedovi, ocekivani_seedovi)

    pobjede = np.count_nonzero(greedy > random)
    p = ttest_ind(greedy, random, equal_var=False).pvalue
    i = int(np.argmin(greedy - random))
    kontekst = (
        f"{pobjede}/{N_PARTIJA} pobjeda, Welch p={p:.6g}, prosjeci "
        f"greedy={greedy.mean():.4f}, random={random.mean():.4f}; "
        f"najlošiji par seed={greedy_seedovi[i]}, greedy={greedy[i]}, random={random[i]}"
    )
    assert pobjede >= 9900, kontekst
    assert p < 0.001, kontekst


def _provjeri_dopustene(
    akcije: NDArray[np.int64 | np.uint8],
    maske: NDArray[np.bool_],
    indeksi: NDArray[np.int64],
    obs: dict[str, Any],
    opis: str,
) -> None:
    izvan_raspona = (akcije < 0) | (akcije >= N_ACTIONS)
    nedopustene = np.flatnonzero(
        izvan_raspona | ~maske[np.arange(len(akcije)), akcije.clip(0, N_ACTIONS - 1)]
    )
    if nedopustene.size:
        i = int(nedopustene[0])
        pytest.fail(f"{opis}, {_stanje_batch(i, indeksi, obs)}, akcija={akcije[i]}")


def test_random_batch_dopustene_akcije_kroz_1000_koraka() -> None:
    random = _igrac("random", seed=0)
    with closing(YambVecEnv(N_BATCH, num_threads=2, copy=False)) as env:
        obs, info = env.reset(seed=BASE_SEED)
        indeksi = np.arange(N_BATCH)
        for korak in range(N_UZORAKA):
            maske = info["action_mask"]
            akcije = random.act_batch(obs, maske)
            _provjeri_dopustene(akcije, maske, indeksi, obs, f"Python, korak={korak}")
            obs, _, gotovo, _, info = env.step(akcije)
            indeksi[gotovo] += N_BATCH


def test_random_rust_i_python_raspodjela_na_istim_maskama() -> None:
    batch, indeksi, maske = _batch_nakon_200_koraka()
    obs = batch.obs_buffers()
    random = _igrac("random", seed=0)
    mjesta = np.arange(N_BATCH)
    rust = np.empty(N_BATCH, dtype=np.uint8)
    brojevi_rust = np.zeros_like(maske, dtype=np.int64)
    brojevi_python = np.zeros_like(brojevi_rust)
    for uzorak in range(N_UZORAKA):
        python = random.act_batch(obs, maske)
        batch.sample_legal_into(rust)
        _provjeri_dopustene(python, maske, indeksi, obs, f"Python, {uzorak=}")
        _provjeri_dopustene(rust, maske, indeksi, obs, f"Rust, {uzorak=}")
        brojevi_python[mjesta, python] += 1
        brojevi_rust[mjesta, rust] += 1

    broj_akcija = maske.sum(axis=1)
    s_dvije = np.flatnonzero(broj_akcija == 2)
    assert s_dvije.size, f"batch sa seedom {BASE_SEED} nema mjesta s dvije dopuštene akcije"
    i = int(s_dvije[0])
    akcije = np.flatnonzero(maske[i])
    udio = brojevi_python[i, akcije[0]] / N_UZORAKA
    assert abs(udio - 0.5) <= 3 * sqrt(0.25 / N_UZORAKA), (
        f"{_stanje_batch(i, indeksi, obs)}, {akcije=}, "
        f"Python={brojevi_python[i, akcije]}, Rust={brojevi_rust[i, akcije]}"
    )

    # Zbroj Pearsonovih χ² statistika po mjestu. Oba uzorka imaju po 1000
    # izvlačenja, pa je očekivana frekvencija za svaku akciju polovica zbroja.
    mala_mjesta = np.flatnonzero((broj_akcija > 1) & (broj_akcija <= 10))
    prvi, drugi = brojevi_python[mala_mjesta], brojevi_rust[mala_mjesta]
    nazivnik = prvi + drugi
    doprinosi = np.divide(
        (prvi - drugi) ** 2,
        nazivnik,
        out=np.zeros_like(nazivnik, dtype=np.float64),
        where=nazivnik > 0,
    ).sum(axis=1)
    stupnjevi_slobode = broj_akcija[mala_mjesta] - 1
    p = chi2.sf(doprinosi.sum(), stupnjevi_slobode.sum())
    i = int(mala_mjesta[np.argmax(doprinosi / stupnjevi_slobode)])
    akcije = np.flatnonzero(maske[i])
    assert p > 0.001, (
        f"χ² p={p:.6g}; najveće odstupanje po stupnju slobode: "
        f"{_stanje_batch(i, indeksi, obs)}, {akcije=}, "
        f"Python={brojevi_python[i, akcije]}, Rust={brojevi_rust[i, akcije]}"
    )


def test_gledanje_greedy_bota() -> None:
    gledanje = Gledanje(load_player("greedy"), "greedy", 42)
    poruke = []
    for _ in range(70):
        gledanje.korak_bota()
        poruke.append(gledanje.zadnje)
        if gledanje.gotovo:
            break
    assert gledanje.gotovo, f"seed=42, {poruke=}"
    assert sum(p.startswith("upisao ") for p in poruke) == 56, f"seed=42, {poruke=}"
    assert not any(p.startswith(("zadržao ", "bacio ")) for p in poruke), f"seed=42, {poruke=}"
    _, ocekivano = odigraj_bota("greedy", 42)
    assert gledanje.ukupno() == ocekivano, f"seed=42, {poruke=}"
