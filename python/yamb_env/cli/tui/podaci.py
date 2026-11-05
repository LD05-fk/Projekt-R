"""Rekordi i postavke sučelja v2 u JSON datotekama (§Kraj partije i rekordi)."""

import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

NAJVISE = 10
ANONIMNO = "ANONIMNA OSOBA"


@dataclass(frozen=True)
class Rekord:
    ime: str
    bodovi: int
    seed: int
    datum: str  # "2026-10-26"


@dataclass(frozen=True)
class Postavke:
    zadnje_ime: str = ""
    tutorial_viden: bool = False


def mapa_podataka() -> Path:
    # Mapa podataka ovisi o varijablama okruženja (os.environ.get vraća None kad varijable nema).
    yamb_data_dir = os.environ.get("YAMB_DATA_DIR")
    if yamb_data_dir:
        return Path(yamb_data_dir)

    xdg_data_home = os.environ.get("XDG_DATA_HOME")
    if xdg_data_home:
        return Path(xdg_data_home) / "yamb"

    return Path.home() / ".local" / "share" / "yamb"


def _citaj(ime: str) -> tuple[dict[str, Any] | None, str | None]:
    putanja = mapa_podataka() / ime

    if not putanja.exists():
        return {}, None

    try:
        podaci = json.loads(putanja.read_text(encoding="utf-8"))
    except ValueError:
        podaci = None

    if isinstance(podaci, dict) and podaci.get("verzija") == 1:
        return podaci, None

    putanja.replace(putanja.with_name(ime + ".pokvaren"))
    return None, f"Datoteka {ime} je bila oštećena, spremljena je kao {ime}.pokvaren"


def _pisi(ime: str, podaci: dict[str, Any]) -> None:
    mapa = mapa_podataka()
    putanja = mapa / ime
    privremena = mapa / (ime + ".tmp")

    mapa.mkdir(parents=True, exist_ok=True)

    tekst = json.dumps(podaci, ensure_ascii=False, indent=2)
    privremena.write_text(tekst, encoding="utf-8")

    privremena.replace(putanja)


def ucitaj_rekorde() -> tuple[list[Rekord], str | None]:
    podaci, poruka = _citaj("rekordi.json")
    if podaci is None:
        return [], poruka

    rekordi = []
    try:
        for zapis in podaci.get("rekordi", []):
            rekordi.append(Rekord(**zapis))
    except TypeError:
        putanja = mapa_podataka() / "rekordi.json"
        putanja.replace(putanja.with_name("rekordi.json.pokvaren"))
        poruka = "Datoteka rekordi.json je bila oštećena, spremljena je kao rekordi.json.pokvaren"
        return [], poruka

    return rekordi, poruka


def spremi_rekorde(rekordi: list[Rekord]) -> None:
    zapisi = []
    for rekord in rekordi:
        zapisi.append(vars(rekord))

    _pisi("rekordi.json", {"verzija": 1, "rekordi": zapisi})


def ucitaj_postavke() -> tuple[Postavke, str | None]:
    podaci, poruka = _citaj("postavke.json")
    if podaci is None:
        return Postavke(), poruka

    zadane = Postavke()
    postavke = Postavke(
        zadnje_ime=podaci.get("zadnje_ime", zadane.zadnje_ime),
        tutorial_viden=podaci.get("tutorial_viden", zadane.tutorial_viden),
    )

    return postavke, poruka


def spremi_postavke(postavke: Postavke) -> None:
    podaci = {"verzija": 1, **vars(postavke)}
    _pisi("postavke.json", podaci)


def mjesto(rekordi: list[Rekord], bodovi: int) -> int | None:
    """Mjesto 0–9 na koje bi rezultat ušao, ili None."""

    iznad = 0
    for rekord in rekordi:
        if rekord.bodovi >= bodovi:
            iznad += 1

    if iznad < NAJVISE:
        return iznad
    return None


def dodaj(rekordi: list[Rekord], novi: Rekord) -> tuple[list[Rekord], int | None]:
    pozicija = mjesto(rekordi, novi.bodovi)
    if pozicija is None:
        return rekordi, None

    novi_popis = list(rekordi)
    novi_popis.insert(pozicija, novi)
    novi_popis = novi_popis[:NAJVISE]

    return novi_popis, pozicija


def normaliziraj_ime(tekst: str) -> str:
    rijeci = tekst.split()
    ime = " ".join(rijeci)

    ime = ime.upper()[:20]
    if ime == "":
        return ANONIMNO
    return ime
