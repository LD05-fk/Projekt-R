"""Igrači: protokoli `Player`/`BatchPlayer` i `load_player` (api/players.md)."""

import importlib
import importlib.util
from collections.abc import Callable
from pathlib import Path
from types import ModuleType
from typing import Any

from yamb_env.errors import PlayerSpecError
from yamb_env.players.base import BatchPlayer, Player
from yamb_env.players.builtin import RandomPlayer

# ime -> tvornica; BOT-02/03/04 dodaju svoje unose
_UGRADENI: dict[str, Callable[..., Any]] = {"random": RandomPlayer}


def _greska(spec: str, razlog: str) -> PlayerSpecError:
    """Greška s originalnim specom, npr. `neispravan igrač 'x': nepoznat ugrađeni igrač`."""
    return PlayerSpecError(f"neispravan igrač '{spec}': {razlog}")


def load_player(spec: str, *, generation: int | None = None, **kwargs: Any) -> Player:
    """Igrač iz specifikacije: ugrađeno ime, `datoteka.py:Klasa` ili `paket.modul:Klasa`."""
    if not spec:
        raise _greska(spec, "prazna specifikacija")

    if spec in _UGRADENI:
        igrac = _napravi(spec, _UGRADENI[spec], kwargs)
    elif ":" not in spec:
        raise _greska(spec, "nepoznat ugrađeni igrač")
    else:
        igrac = _vanjski(spec, kwargs)

    if generation is not None:
        igrac.generation = generation

    if not isinstance(igrac, Player):
        raise _greska(spec, "klasa nema name, generation, act i reset")
    return igrac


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
    """Učitaj `.py` datoteku (putanja relativna na trenutni direktorij) kao modul."""
    if not putanja.is_file():
        raise _greska(spec, "datoteka ne postoji")

    opis = importlib.util.spec_from_file_location(putanja.stem, putanja)
    if opis is None or opis.loader is None:
        raise _greska(spec, "datoteka se ne može učitati")
    modul = importlib.util.module_from_spec(opis)
    opis.loader.exec_module(modul)
    return modul


def _iz_paketa(spec: str, izvor: str) -> ModuleType:
    """Uvezi modul po imenu (`paket.modul`)."""
    try:
        return importlib.import_module(izvor)
    except ImportError as e:
        raise _greska(spec, "modul ne postoji") from e


__all__ = ["BatchPlayer", "Player", "load_player"]
