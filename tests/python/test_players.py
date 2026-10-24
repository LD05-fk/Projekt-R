"""Unit testovi sučelja igrača, `load_player` i bota `random` (BOT-01-BE, korak 6).

Vanjski igrači pišu se u privremene `.py` datoteke (`tmp_path`); grana `paket.modul:Klasa`
dobiva svoj paket preko `monkeypatch.syspath_prepend`.
"""

from pathlib import Path
from typing import Any

import numpy as np
import pytest
from hypothesis import given
from hypothesis import strategies as st

from yamb_env import errors
from yamb_env.players import BatchPlayer, Player, load_player
from yamb_env.players.builtin import RandomPlayer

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
"""


@pytest.fixture
def igraci(tmp_path: Path) -> Path:
    """Datoteka `igraci.py` s ispravnim i neispravnim igračima."""
    putanja = tmp_path / "igraci.py"
    putanja.write_text(IGRACI_PY, encoding="utf-8")
    return putanja


@pytest.fixture
def paket(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> str:
    """Uvozivi paket `bot01_paket.agent` s istim igračima; vraća ime modula."""
    mapa = tmp_path / "bot01_paket"
    mapa.mkdir()
    (mapa / "__init__.py").write_text("", encoding="utf-8")
    (mapa / "agent.py").write_text(IGRACI_PY, encoding="utf-8")
    monkeypatch.syspath_prepend(str(tmp_path))
    return "bot01_paket.agent"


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


def test_ugradeno_ime_ima_prednost(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    # modul `random` iz standardne biblioteke ne smije zasjeniti ugrađenog bota
    monkeypatch.chdir(tmp_path)
    assert isinstance(load_player("random"), RandomPlayer)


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
