"""Igrači: protokoli `Player`/`BatchPlayer` i `load_player` (api/players.md)."""

import hashlib
import importlib
import importlib.util
import os
import sys
import urllib.parse
from collections.abc import Callable
from pathlib import Path
from types import ModuleType
from typing import Any

from yamb_env.errors import PlayerSpecError
from yamb_env.players.base import BatchPlayer, Player
from yamb_env.players.builtin import GreedyPlayer, RandomPlayer

OBS_MODES = ("dict", "flat")

_UGRADENI: dict[str, Callable[..., Any]] = {"random": RandomPlayer, "greedy": GreedyPlayer}


def _greska(spec: str, razlog: str) -> PlayerSpecError:
    """Greška s originalnim specom, npr. `neispravan igrač 'x': nepoznat ugrađeni igrač`."""
    return PlayerSpecError(f"neispravan igrač '{spec}': {razlog}")


def load_player(spec: str, *, generation: int | None = None, **kwargs: Any) -> Player:
    """Igrač iz speca: ugrađeno ime, `noisy:…`, `datoteka.py:Klasa` ili `paket.modul:Klasa`."""
    if not spec:
        raise _greska(spec, "prazna specifikacija")

    if spec in _UGRADENI:
        igrac = _napravi(spec, _UGRADENI[spec], kwargs)
    elif spec.startswith("noisy:"):
        # Prije grane s ":", inače bi se "noisy" tražio kao Python modul.
        if kwargs:
            raise _greska(spec, "noisy ne prima dodatne argumente; postavke idu iza '?'")
        igrac = _noisy(spec)
    elif ":" not in spec:
        raise _greska(spec, "nepoznat ugrađeni igrač")
    else:
        igrac = _vanjski(spec, kwargs)

    # provjera prije dodjele: inače bi generation=… "popravio" klasu bez tog atributa
    if not isinstance(igrac, Player):
        raise _greska(spec, "klasa nema name, generation, act i reset")

    if generation is not None:
        try:
            igrac.generation = generation
        except Exception as e:  # __slots__, frozen dataclass, vlastiti __setattr__
            raise _greska(spec, f"ne može se postaviti generation: {e}") from e
    return igrac


def obs_mode_of(player: Player) -> str:
    """Oblik opažanja koji igrač traži: atribut `obs_mode` ("dict" ili "flat"), zadano "dict"."""
    oblik = getattr(player, "obs_mode", "dict")
    if oblik not in OBS_MODES:
        raise PlayerSpecError(f"igrač {player.name}: nepoznat obs_mode {oblik!r} (dict, flat)")
    return oblik


def _noisy(spec: str) -> Any:
    """`NoisyPlayer` iz speca `noisy:<osnova>?skill=<0..1>[&seed=<int>]`."""
    # Npr. "noisy:greedy?skill=0.7&seed=3" -> osnova "greedy", upit "skill=0.7&seed=3".
    osnova, _, upit = spec.removeprefix("noisy:").partition("?")
    if osnova not in ("greedy", "heuristic"):
        raise _greska(spec, "osnova mora biti greedy ili heuristic")
    if osnova not in _UGRADENI:
        raise _greska(spec, f"igrač {osnova} još ne postoji")
    if upit == "":
        raise _greska(spec, "nedostaje skill, npr. noisy:greedy?skill=0.7")

    try:
        parametri = urllib.parse.parse_qs(upit, keep_blank_values=True, strict_parsing=True)
    except ValueError as e:
        raise _greska(spec, "postavke moraju biti oblika skill=0.7&seed=3") from e

    # Svaka vrijednost je lista, jer se isti parametar u tekstu može ponoviti.
    for ime, vrijednosti in parametri.items():
        if ime not in ("skill", "seed"):
            raise _greska(spec, f"nepoznat parametar {ime!r} (dopušteno skill i seed)")
        if len(vrijednosti) > 1:
            raise _greska(spec, f"parametar {ime} zadan je više puta")
    if "skill" not in parametri:
        raise _greska(spec, "nedostaje skill, npr. noisy:greedy?skill=0.7")

    try:
        skill = float(parametri["skill"][0])
    except ValueError as e:
        raise _greska(spec, "skill mora biti broj od 0 do 1") from e
    if not 0 <= skill <= 1:
        raise _greska(spec, "skill mora biti broj od 0 do 1")

    seed = 0
    if "seed" in parametri:
        try:
            seed = int(parametri["seed"][0])
        except ValueError as e:
            raise _greska(spec, "seed mora biti cijeli broj od 0 naviše") from e
        if seed < 0:
            raise _greska(spec, "seed mora biti cijeli broj od 0 naviše")

    # Uvoz tek ovdje: noisy.py uvozi iz ovog paketa, pa bi se na vrhu uvozili u krug.
    from yamb_env.players.noisy import NoisyPlayer

    return NoisyPlayer(load_player(osnova), skill, seed)


def _napravi(spec: str, tvornica: Callable[..., Any], kwargs: dict[str, Any]) -> Any:
    """Pozovi konstruktor; svaka njegova iznimka postaje `PlayerSpecError`."""
    try:
        return tvornica(**kwargs)
    except Exception as e:
        raise _greska(spec, f"konstruktor nije uspio: {e}") from e


def _vanjski(spec: str, kwargs: dict[str, Any]) -> Any:
    """Vanjska klasa iz `datoteka.py:Klasa` ili `paket.modul:Klasa`."""
    izvor, _, ime_klase = spec.rpartition(":")
    if izvor.endswith(".py"):
        modul = _iz_datoteke(spec, Path(izvor))
    else:
        modul = _iz_paketa(spec, izvor)

    klasa = getattr(modul, ime_klase, None)
    if klasa is None:
        raise _greska(spec, "klasa ne postoji")
    return _napravi(spec, klasa, kwargs)


def _iz_datoteke(spec: str, putanja: Path) -> ModuleType:
    """Učitaj `.py` datoteku (putanja relativna na trenutni direktorij) kao modul.

    Modul se upisuje u `sys.modules` pod imenom izvedenim iz apsolutne putanje
    (`_yamb_igrac_<hash>`): `@dataclass`, `pickle` i `get_type_hints` traže modul klase
    ondje, a dvije datoteke istog imena se ne sudaraju i ne zasjenjuju standardnu
    biblioteku. Kao i `import`, ista datoteka se u procesu izvršava samo jednom.
    """
    if not putanja.is_file():
        raise _greska(spec, "datoteka ne postoji")

    puna = putanja.resolve()
    ime = "_yamb_igrac_" + hashlib.sha256(os.fsencode(puna)).hexdigest()[:16]
    if ime in sys.modules:
        return sys.modules[ime]

    opis = importlib.util.spec_from_file_location(ime, puna)
    if opis is None or opis.loader is None:
        raise _greska(spec, "datoteka se ne može učitati")
    modul = importlib.util.module_from_spec(opis)
    sys.modules[ime] = modul
    try:
        opis.loader.exec_module(modul)
    except Exception as e:
        sys.modules.pop(ime, None)  # da sljedeći pokušaj (npr. nakon popravka) izvrši datoteku
        raise _greska(spec, f"datoteka se ne može izvršiti: {type(e).__name__}: {e}") from e
    return modul


def _iz_paketa(spec: str, izvor: str) -> ModuleType:
    """Uvezi modul po imenu (`paket.modul`)."""
    if not izvor or izvor.startswith("."):
        raise _greska(spec, "ispred ':' mora biti datoteka .py ili puno ime modula")
    try:
        return importlib.import_module(izvor)
    except ModuleNotFoundError as e:
        # nedostaje li sam modul (ili njegov paket), ili nešto što modul uvozi (npr. torch)
        if e.name is not None and (e.name == izvor or izvor.startswith(e.name + ".")):
            raise _greska(spec, "modul ne postoji") from e
        raise _greska(spec, f"modul se ne može uvesti: {type(e).__name__}: {e}") from e
    except Exception as e:
        raise _greska(spec, f"modul se ne može uvesti: {type(e).__name__}: {e}") from e


__all__ = ["BatchPlayer", "Player", "load_player", "obs_mode_of"]
