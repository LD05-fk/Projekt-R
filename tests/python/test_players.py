"""Testovi sučelja igrača, `load_player` i bota `random`.

Unit testovi (BOT-01-BE, korak 6) pišu vanjske igrače u privremene `.py` datoteke
(`tmp_path`); grana `paket.modul:Klasa` dobiva svoj paket preko `monkeypatch.syspath_prepend`.

Integracijski testovi (BOT-01-TEST, na kraju datoteke) učitavaju testne igrače iz
`tests/python/fixtures/dummy_player.py`, i kao datoteku i kao paket, te igraju partije u
`YambEnv`. Pad igranja ispisuje seed partije i seed bota.
"""

import os
import pickle
import sys
import typing
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from hypothesis import given
from hypothesis import strategies as st

from tests.python.fixtures import dummy_player
from yamb_env import errors, players
from yamb_env.env import YambEnv
from yamb_env.players import BatchPlayer, Player, load_player, obs_mode_of
from yamb_env.players.builtin import RandomPlayer
from yamb_env.seeding import game_seed

IGRACI_PY = """
class Agent:
    def __init__(self, x=0):
        self.name = "agent"
        self.generation = 7
        self.x = x

    def act(self, obs, action_mask):
        return 0

    def reset(self):
        pass


class BezKwargs:
    def __init__(self):
        self.name = "bez"
        self.generation = None

    def act(self, obs, action_mask):
        return 0

    def reset(self):
        pass


class Pukne:
    def __init__(self):
        raise ValueError("namjerno")


class BezAct:
    def __init__(self):
        self.name = "bez_act"
        self.generation = None

    def reset(self):
        pass


class Batch(Agent):
    def act_batch(self, obs, action_masks):
        return action_masks.argmax(axis=1)


class BezGeneration:
    def __init__(self):
        self.name = "bez_generation"

    def act(self, obs, action_mask):
        return 0

    def reset(self):
        pass
"""

# `from __future__ import annotations` + `@dataclass` traži modul klase u `sys.modules`
DATACLASS_PY = """
from __future__ import annotations

from dataclasses import dataclass


@dataclass
class Agent:
    name: str = "dc"
    generation: int | None = None

    def act(self, obs: dict, action_mask: object) -> int:
        return 0

    def reset(self) -> None:
        pass


@dataclass(frozen=True)
class Zamrznut:
    name: str = "zamrznut"
    generation: int | None = None

    def act(self, obs: dict, action_mask: object) -> int:
        return 0

    def reset(self) -> None:
        pass
"""


@pytest.fixture
def igraci(tmp_path: Path) -> Path:
    """Datoteka `igraci.py` s ispravnim i neispravnim igračima."""
    putanja = tmp_path / "igraci.py"
    putanja.write_text(IGRACI_PY, encoding="utf-8")
    return putanja


def napisi(mapa: Path, ime: str, sadrzaj: str) -> Path:
    mapa.mkdir(parents=True, exist_ok=True)
    putanja = mapa / ime
    putanja.write_text(sadrzaj, encoding="utf-8")
    return putanja


@pytest.fixture
def paket(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[str]:
    """Uvozivi paket `bot01_paket` (`agent`, `ovisnost`, `pukne`); vraća ime modula `agent`."""
    mapa = tmp_path / "bot01_paket"
    napisi(mapa, "__init__.py", "")
    napisi(mapa, "agent.py", IGRACI_PY)
    napisi(mapa, "ovisnost.py", "import bot01_nema_ovisnosti\n")
    napisi(mapa, "pukne.py", "raise RuntimeError('namjerno')\n")
    monkeypatch.syspath_prepend(str(tmp_path))
    yield "bot01_paket.agent"
    for ime in [m for m in sys.modules if m.startswith("bot01_")]:
        del sys.modules[ime]


# --- grane prepoznavanja speca ---


def test_ugradeni_random() -> None:
    igrac = load_player("random")
    assert isinstance(igrac, RandomPlayer)
    assert isinstance(igrac, Player)
    assert igrac.name == "random"
    assert igrac.generation is None


def test_ugradeni_kwargs_idu_u_konstruktor() -> None:
    maska = np.ones(102, dtype=np.bool_)
    a, b = load_player("random", seed=5), RandomPlayer(seed=5)
    assert [a.act({}, maska) for _ in range(50)] == [b.act({}, maska) for _ in range(50)]


def test_iz_datoteke_apsolutna_putanja(igraci: Path) -> None:
    igrac = load_player(f"{igraci}:Agent", x=3)
    assert igrac.name == "agent"
    assert vars(igrac)["x"] == 3


def test_iz_datoteke_relativna_putanja(igraci: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(igraci.parent)
    assert load_player("igraci.py:Agent").name == "agent"


def test_iz_paketa(paket: str) -> None:
    igrac = load_player(f"{paket}:Agent", x=4)
    assert igrac.name == "agent"
    assert vars(igrac)["x"] == 4


def test_iz_paketa_ugradeni_modul() -> None:
    igrac = load_player("yamb_env.players.builtin:RandomPlayer", seed=1)
    assert isinstance(igrac, RandomPlayer)


def test_ugradeno_ime_ima_prednost(monkeypatch: pytest.MonkeyPatch) -> None:
    # registar se gleda prije dijeljenja na ':' (važno za `noisy:…` iz BOT-04): ugrađeni
    # unos s dvotočkom pobjeđuje modul istog imena (`json.dumps` bi inače bio "klasa")
    monkeypatch.setitem(players._UGRADENI, "json:dumps", RandomPlayer)
    assert isinstance(load_player("json:dumps"), RandomPlayer)


# --- generation ---


def test_generation_postavlja_se_nakon_konstrukcije(igraci: Path) -> None:
    # BezKwargs.__init__ ne prima argumente: da se generation prosljeđuje, pao bi
    igrac = load_player(f"{igraci}:BezKwargs", generation=4)
    assert igrac.generation == 4


def test_generation_none_ne_dira_atribut(igraci: Path) -> None:
    assert load_player(f"{igraci}:Agent").generation == 7
    assert load_player(f"{igraci}:Agent", generation=0).generation == 0


def test_generation_ugradeni() -> None:
    assert load_player("random", generation=3).generation == 3


# --- PlayerSpecError ---


def provjeri_gresku(spec: str, razlog: str, **kwargs: Any) -> errors.PlayerSpecError:
    with pytest.raises(errors.PlayerSpecError) as info:
        load_player(spec, **kwargs)
    assert info.value.code == "PLAYER_SPEC"
    assert str(info.value) == f"neispravan igrač '{spec}': {razlog}"
    return info.value


def test_greska_prazan_spec() -> None:
    provjeri_gresku("", "prazna specifikacija")


@pytest.mark.parametrize("spec", ["nepostoji", "Random", "random ", "greedy"])
def test_greska_nepoznato_ime(spec: str) -> None:
    provjeri_gresku(spec, "nepoznat ugrađeni igrač")


def test_greska_nepostojeca_datoteka(tmp_path: Path) -> None:
    provjeri_gresku(f"{tmp_path / 'nema.py'}:Agent", "datoteka ne postoji")


def test_greska_putanja_je_mapa(tmp_path: Path) -> None:
    mapa = tmp_path / "mapa.py"
    mapa.mkdir()
    provjeri_gresku(f"{mapa}:Agent", "datoteka ne postoji")


@pytest.mark.parametrize("modul", ["bot01_nepostojeci_modul", "yamb_env.nepostoji"])
def test_greska_nepostojeci_modul(modul: str) -> None:
    greska = provjeri_gresku(f"{modul}:Klasa", "modul ne postoji")
    assert isinstance(greska.__cause__, ImportError)


@pytest.mark.parametrize("klasa", ["Nema", ""])
def test_greska_nepostojeca_klasa_u_datoteci(igraci: Path, klasa: str) -> None:
    provjeri_gresku(f"{igraci}:{klasa}", "klasa ne postoji")


def test_greska_nepostojeca_klasa_u_modulu(paket: str) -> None:
    provjeri_gresku("json:Nema", "klasa ne postoji")
    provjeri_gresku(f"{paket}:Nema", "klasa ne postoji")


def test_greska_nepoznati_kwargs() -> None:
    with pytest.raises(errors.PlayerSpecError, match="konstruktor nije uspio") as info:
        load_player("random", nepostoji=1)
    assert isinstance(info.value.__cause__, TypeError)


def test_greska_konstruktor_baci(igraci: Path) -> None:
    provjeri_gresku(f"{igraci}:Pukne", "konstruktor nije uspio: namjerno")


def test_greska_instanca_bez_act(igraci: Path, paket: str) -> None:
    for spec in (f"{igraci}:BezAct", f"{paket}:BezAct"):
        provjeri_gresku(spec, "klasa nema name, generation, act i reset")


@pytest.mark.parametrize("generation", [None, 3])
def test_greska_bez_generation_ne_ovisi_o_argumentu(igraci: Path, generation: int | None) -> None:
    # provjera ide prije dodjele, pa generation=3 ne "popravlja" klasu bez tog atributa
    provjeri_gresku(
        f"{igraci}:BezGeneration",
        "klasa nema name, generation, act i reset",
        generation=generation,
    )


def test_greska_generation_ne_moze_se_postaviti(tmp_path: Path) -> None:
    datoteka = napisi(tmp_path, "dc.py", DATACLASS_PY)
    assert load_player(f"{datoteka}:Zamrznut").name == "zamrznut"
    with pytest.raises(errors.PlayerSpecError, match="ne može se postaviti generation"):
        load_player(f"{datoteka}:Zamrznut", generation=2)


@pytest.mark.parametrize(
    ("sadrzaj", "vrsta"),
    [
        ("def x(:\n", "SyntaxError"),
        ("import bot01_nema_ovisnosti\n", "ModuleNotFoundError"),
        ("raise RuntimeError('namjerno')\n", "RuntimeError"),
    ],
)
def test_greska_datoteka_se_ne_moze_izvrsiti(tmp_path: Path, sadrzaj: str, vrsta: str) -> None:
    datoteka = napisi(tmp_path, "agent.py", sadrzaj)
    prije = set(sys.modules)
    with pytest.raises(errors.PlayerSpecError) as info:
        load_player(f"{datoteka}:Agent")
    assert str(info.value).startswith(
        f"neispravan igrač '{datoteka}:Agent': datoteka se ne može izvršiti: {vrsta}"
    )
    assert set(sys.modules) == prije  # neuspjeli modul ne ostaje upisan


def test_popravljena_datoteka_ucitava_se_ponovno(tmp_path: Path) -> None:
    datoteka = napisi(tmp_path, "agent.py", "def x(:\n")
    with pytest.raises(errors.PlayerSpecError):
        load_player(f"{datoteka}:Agent")
    datoteka.write_text(IGRACI_PY, encoding="utf-8")
    assert load_player(f"{datoteka}:Agent").name == "agent"


@pytest.mark.parametrize("spec", [":Agent", ".agent:Agent", "..x:Agent"])
def test_greska_bez_izvora_ili_relativni_modul(spec: str) -> None:
    provjeri_gresku(spec, "ispred ':' mora biti datoteka .py ili puno ime modula")


def test_greska_modulu_nedostaje_ovisnost(paket: str) -> None:
    # modul postoji, ali uvozi nešto čega nema: poruka to mora reći, a ne "modul ne postoji"
    provjeri_gresku(
        "bot01_paket.ovisnost:Agent",
        "modul se ne može uvesti: ModuleNotFoundError: No module named 'bot01_nema_ovisnosti'",
    )


def test_greska_modul_baci_pri_uvozu(paket: str) -> None:
    provjeri_gresku("bot01_paket.pukne:Agent", "modul se ne može uvesti: RuntimeError: namjerno")


def test_greska_nepostojeci_paket_modula(paket: str) -> None:
    provjeri_gresku("bot01_nema_paketa.agent:Agent", "modul ne postoji")
    provjeri_gresku("bot01_paket.nema:Agent", "modul ne postoji")


# --- modul iz datoteke u sys.modules ---


def test_dataclass_s_future_annotations(tmp_path: Path) -> None:
    datoteka = napisi(tmp_path, "dc.py", DATACLASS_PY)
    igrac = load_player(f"{datoteka}:Agent", generation=1)
    assert igrac.name == "dc"
    assert igrac.generation == 1
    assert typing.get_type_hints(type(igrac))["generation"] == int | None
    kopija = pickle.loads(pickle.dumps(igrac))
    assert type(kopija) is type(igrac)
    assert kopija == igrac


def test_iste_datoteke_istog_imena_ne_sudaraju_se(tmp_path: Path) -> None:
    prva = napisi(tmp_path / "g1", "agent.py", IGRACI_PY)
    druga = napisi(tmp_path / "g2", "agent.py", IGRACI_PY.replace('"agent"', '"druga"'))
    assert load_player(f"{prva}:Agent").name == "agent"
    assert load_player(f"{druga}:Agent").name == "druga"


@pytest.mark.skipif(sys.platform != "linux", reason="ime datoteke koje nije UTF-8 dopušta Linux")
def test_putanja_koja_nije_utf8(tmp_path: Path) -> None:
    datoteka = napisi(tmp_path, os.fsdecode(b"agent\xff.py"), IGRACI_PY)
    assert load_player(f"{datoteka}:Agent").name == "agent"


def test_datoteka_ne_zasjenjuje_standardnu_biblioteku(tmp_path: Path) -> None:
    import json

    datoteka = napisi(tmp_path, "json.py", IGRACI_PY)
    assert load_player(f"{datoteka}:Agent").name == "agent"
    assert sys.modules["json"] is json


def test_ista_datoteka_izvrsava_se_jednom(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    datoteka = napisi(tmp_path, "igraci.py", IGRACI_PY)
    a = load_player(f"{datoteka}:Agent")
    monkeypatch.chdir(tmp_path)
    b = load_player("igraci.py:Agent")  # ista datoteka, relativna putanja
    assert type(a) is type(b)


# --- protokoli ---


def test_batch_player_protokol(igraci: Path) -> None:
    batch = load_player(f"{igraci}:Batch")
    assert isinstance(batch, BatchPlayer)
    assert not isinstance(load_player(f"{igraci}:Agent"), BatchPlayer)


# --- bot random ---


def test_random_ponovljiv_po_seedu() -> None:
    maska = np.ones(102, dtype=np.bool_)
    a, b, c = RandomPlayer(9), RandomPlayer(9), RandomPlayer(10)
    niz_a = [a.act({}, maska) for _ in range(100)]
    assert niz_a == [b.act({}, maska) for _ in range(100)]
    assert niz_a != [c.act({}, maska) for _ in range(100)]


def test_random_reset_ne_vraca_generator() -> None:
    maska = np.ones(102, dtype=np.bool_)
    igrac, referenca = RandomPlayer(3), RandomPlayer(3)
    prvi = [igrac.act({}, maska) for _ in range(20)]
    igrac.reset()
    drugi = [igrac.act({}, maska) for _ in range(20)]
    assert prvi + drugi == [referenca.act({}, maska) for _ in range(40)]


def test_random_bez_dopustenih_akcija() -> None:
    with pytest.raises(ValueError, match="RandomPlayer.act: nema dopuštenih akcija"):
        RandomPlayer(0).act({}, np.zeros(102, dtype=np.bool_))


def test_random_jedina_dopustena() -> None:
    maska = np.zeros(102, dtype=np.bool_)
    maska[57] = True
    igrac = RandomPlayer(0)
    assert {igrac.act({}, maska) for _ in range(20)} == {57}


@given(
    seed=st.integers(0, 2**64 - 1),
    maska=st.lists(st.booleans(), min_size=102, max_size=102),
    istina=st.integers(0, 101),
)
def test_random_nikad_izvan_maske(seed: int, maska: list[bool], istina: int) -> None:
    maska[istina] = True  # barem jedna dopuštena akcija
    niz = np.array(maska, dtype=np.bool_)
    igrac = RandomPlayer(seed)
    for _ in range(10):
        a = igrac.act({}, niz)
        assert type(a) is int
        assert niz[a]


# --- BOT-01-TEST: učitavanje testnih igrača ---

KORIJEN = Path(__file__).resolve().parents[2]
DUMMY_PY = "tests/python/fixtures/dummy_player.py"
DUMMY_MODUL = "tests.python.fixtures.dummy_player"


@pytest.fixture
def u_korijenu(monkeypatch: pytest.MonkeyPatch) -> None:
    """Relativne putanje u specu (`tests/python/…`) odnose se na korijen repozitorija."""
    monkeypatch.chdir(KORIJEN)


def test_spec_random() -> None:
    igrac = load_player("random")
    assert isinstance(igrac, Player)
    assert igrac.name == "random"
    assert igrac.generation is None
    assert load_player("random", generation=3).generation == 3


def test_spec_dummy_iz_datoteke(u_korijenu: None) -> None:
    igrac = load_player(f"{DUMMY_PY}:DummyPlayer", x=1)
    # klasa iz datoteke živi u vlastitom modulu, pa nije isti objekt kao dummy_player.DummyPlayer
    assert type(igrac).__name__ == "DummyPlayer"
    assert type(igrac).__module__.startswith("_yamb_igrac_")
    assert isinstance(igrac, Player)
    assert vars(igrac)["kwargs"] == {"x": 1}


def test_spec_dummy_iz_paketa() -> None:
    igrac = load_player(f"{DUMMY_MODUL}:DummyPlayer", x=2)
    assert isinstance(igrac, dummy_player.DummyPlayer)
    assert igrac.kwargs == {"x": 2}


@pytest.mark.parametrize(
    ("spec", "kwargs"),
    [
        ("", {}),
        ("nepostoji", {}),
        ("nema.py:Klasa", {}),
        (f"{DUMMY_MODUL}:NemaKlase", {}),
        (f"{DUMMY_MODUL}:BezAct", {}),
        (f"{DUMMY_PY}:BezAct", {}),
        ("random", {"nepoznato": 1}),
    ],
    ids=[
        "prazan",
        "nepostoji",
        "nema_datoteke",
        "nema_klase",
        "bez_act",
        "bez_act_datoteka",
        "nepoznat_kwarg",
    ],
)
def test_spec_neispravan(u_korijenu: None, spec: str, kwargs: dict[str, Any]) -> None:
    with pytest.raises(errors.PlayerSpecError) as info:
        load_player(spec, **kwargs)
    assert info.value.code == "PLAYER_SPEC"
    assert f"'{spec}'" in str(info.value)


# --- BOT-01-TEST: igranje u YambEnv ---


def odigraj(env: YambEnv, igrac: Player, seed: int) -> dict[str, Any]:
    """Igrač odigra cijelu partiju sa seedom okružja `seed`; vraća `info["episode"]`."""
    obs, info = env.reset(seed=seed)
    igrac.reset()
    gotovo = False
    while not gotovo:
        obs, _, gotovo, _, info = env.step(igrac.act(obs, info["action_mask"]))
    assert "episode" in info
    episode: dict[str, Any] = info["episode"]
    return episode


def test_random_2000_partija() -> None:
    env = YambEnv(reward_mode="dense")
    for i in range(2000):
        seed = game_seed(20261019, i)
        try:
            episode = odigraj(env, load_player("random", seed=i), seed)
        except Exception as e:
            raise AssertionError(
                f"partija i={i}: seed okružja {seed}, seed bota {i}: {type(e).__name__}: {e}"
            ) from e
        assert episode["seed"] == seed


def test_random_ponovljiv_u_partiji() -> None:
    env = YambEnv()

    def akcije(seed_bota: int) -> bytes:
        niz: bytes = odigraj(env, load_player("random", seed=seed_bota), 42)["actions"]
        return niz

    assert akcije(7) == akcije(7)
    assert akcije(7) != akcije(8)


def test_dummy_iz_datoteke_odigra_partiju(u_korijenu: None) -> None:
    igrac = load_player(f"{DUMMY_PY}:DummyPlayer")
    episode = odigraj(YambEnv(), igrac, game_seed(20261019, 0))
    assert len(episode["actions"]) > 0


class _IgracBezObsMode:
    name = "bez"
    generation = None

    def act(self, obs: Any, action_mask: Any) -> int:
        return 0

    def reset(self) -> None:
        pass


class _IgracSObsMode(_IgracBezObsMode):
    def __init__(self, obs_mode: Any) -> None:
        self.obs_mode = obs_mode


def test_obs_mode_of_bez_atributa_je_dict() -> None:
    assert obs_mode_of(_IgracBezObsMode()) == "dict"
    assert obs_mode_of(load_player("random")) == "dict"


@pytest.mark.parametrize("oblik", ["dict", "flat"])
def test_obs_mode_of_cita_atribut(oblik: str) -> None:
    assert obs_mode_of(_IgracSObsMode(oblik)) == oblik


@pytest.mark.parametrize("oblik", ["x", "", "Flat", None, 1])
def test_obs_mode_of_nepoznat_oblik(oblik: Any) -> None:
    with pytest.raises(errors.PlayerSpecError) as e:
        obs_mode_of(_IgracSObsMode(oblik))
    assert str(e.value) == f"igrač bez: nepoznat obs_mode {oblik!r} (dict, flat)"


def test_obs_mode_of_izvezen() -> None:
    assert "obs_mode_of" in players.__all__
