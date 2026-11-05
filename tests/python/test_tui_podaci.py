"""Testovi rekorda i postavki sučelja v2 (CLI-01-FE3): `podaci.py`, bez Textuala i bez terminala.

Svi testovi koriste privremenu mapu podataka (`YAMB_DATA_DIR`), pa ne diraju prave rekorde.
"""

import json
from pathlib import Path

import pytest

from yamb_env.cli.tui.podaci import (
    ANONIMNO,
    NAJVISE,
    Postavke,
    Rekord,
    dodaj,
    mapa_podataka,
    mjesto,
    normaliziraj_ime,
    spremi_postavke,
    spremi_rekorde,
    ucitaj_postavke,
    ucitaj_rekorde,
)


@pytest.fixture(autouse=True)
def mapa(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Path:
    """Mapa podataka svakog testa je prazna privremena mapa."""
    monkeypatch.setenv("YAMB_DATA_DIR", str(tmp_path))
    return tmp_path


def rekord(bodovi: int, ime: str = "LUKA", seed: int = 1, datum: str = "2026-10-26") -> Rekord:
    return Rekord(ime=ime, bodovi=bodovi, seed=seed, datum=datum)


def popis(*bodovi: int) -> list[Rekord]:
    return [rekord(b) for b in bodovi]


# --- mapa_podataka ---


def test_mapa_yamb_data_dir_ima_prednost(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setenv("XDG_DATA_HOME", "/negdje/drugdje")
    assert mapa_podataka() == tmp_path


def test_mapa_xdg_data_home(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.delenv("YAMB_DATA_DIR")
    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path))
    assert mapa_podataka() == tmp_path / "yamb"


def test_mapa_zadana_u_pocetnoj_mapi(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.delenv("YAMB_DATA_DIR")
    monkeypatch.delenv("XDG_DATA_HOME", raising=False)
    monkeypatch.setenv("HOME", str(tmp_path))
    assert mapa_podataka() == tmp_path / ".local" / "share" / "yamb"


def test_prazne_varijable_se_preskacu(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setenv("YAMB_DATA_DIR", "")
    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path))
    assert mapa_podataka() == tmp_path / "yamb"


# --- čitanje i pisanje ---


def test_nepostojece_datoteke_daju_prazno_bez_poruke() -> None:
    assert ucitaj_rekorde() == ([], None)
    assert ucitaj_postavke() == (Postavke(), None)


def test_rekordi_krug_spremi_ucitaj(mapa: Path) -> None:
    rekordi = [rekord(900, "ĆIRO"), rekord(800, "ANA", seed=7, datum="2026-11-01")]
    spremi_rekorde(rekordi)
    assert ucitaj_rekorde() == (rekordi, None)

    sirovo = json.loads((mapa / "rekordi.json").read_text(encoding="utf-8"))
    assert sirovo["verzija"] == 1
    assert len(sirovo["rekordi"]) == 2


def test_zapis_ne_pretvara_slova_u_kodove(mapa: Path) -> None:
    spremi_rekorde([rekord(900, "ĆIRO")])
    assert "ĆIRO" in (mapa / "rekordi.json").read_text(encoding="utf-8")


def test_postavke_krug_spremi_ucitaj() -> None:
    postavke = Postavke(zadnje_ime="LUKA", tutorial_viden=True)
    spremi_postavke(postavke)
    assert ucitaj_postavke() == (postavke, None)


def test_postavke_bez_polja_ostaju_zadane(mapa: Path) -> None:
    (mapa / "postavke.json").write_text('{"verzija": 1}', encoding="utf-8")
    assert ucitaj_postavke() == (Postavke(), None)


def test_pisanje_stvara_mapu(monkeypatch: pytest.MonkeyPatch, mapa: Path) -> None:
    nova = mapa / "nepostojeca" / "yamb"
    monkeypatch.setenv("YAMB_DATA_DIR", str(nova))
    spremi_rekorde(popis(500))
    assert (nova / "rekordi.json").exists()


def test_pisanje_ne_ostavlja_privremenu_datoteku(mapa: Path) -> None:
    spremi_rekorde(popis(500))
    assert not (mapa / "rekordi.json.tmp").exists()


# --- oštećene datoteke ---


@pytest.mark.parametrize(
    "sadrzaj",
    [
        "ovo nije json",
        "[1, 2, 3]",
        "5",
        "{}",
        '{"verzija": 2, "rekordi": []}',
    ],
)
def test_ostecena_datoteka_rekorda(mapa: Path, sadrzaj: str) -> None:
    (mapa / "rekordi.json").write_text(sadrzaj, encoding="utf-8")

    rekordi, poruka = ucitaj_rekorde()

    assert rekordi == []
    assert poruka is not None
    assert "rekordi.json.pokvaren" in poruka
    assert not (mapa / "rekordi.json").exists()
    assert (mapa / "rekordi.json.pokvaren").read_text(encoding="utf-8") == sadrzaj


def test_datoteka_koja_nije_utf8_je_ostecena(mapa: Path) -> None:
    (mapa / "rekordi.json").write_bytes(b"\xff\xfe\x00")
    rekordi, poruka = ucitaj_rekorde()
    assert rekordi == []
    assert poruka is not None


def test_zapis_s_visakom_polja_je_ostecen(mapa: Path) -> None:
    zapis = {"ime": "LUKA", "bodovi": 1, "seed": 1, "datum": "2026-10-26", "visak": 0}
    (mapa / "rekordi.json").write_text(
        json.dumps({"verzija": 1, "rekordi": [zapis]}), encoding="utf-8"
    )

    rekordi, poruka = ucitaj_rekorde()

    assert rekordi == []
    assert poruka is not None
    assert (mapa / "rekordi.json.pokvaren").exists()


def test_zapis_kojem_polje_nedostaje_je_ostecen(mapa: Path) -> None:
    (mapa / "rekordi.json").write_text(
        json.dumps({"verzija": 1, "rekordi": [{"ime": "LUKA"}]}), encoding="utf-8"
    )
    rekordi, poruka = ucitaj_rekorde()
    assert rekordi == []
    assert poruka is not None


def test_nakon_ostecenja_kreće_se_od_prazne(mapa: Path) -> None:
    (mapa / "rekordi.json").write_text("smeće", encoding="utf-8")
    ucitaj_rekorde()
    assert ucitaj_rekorde() == ([], None)


def test_ostecene_postavke(mapa: Path) -> None:
    (mapa / "postavke.json").write_text("smeće", encoding="utf-8")

    postavke, poruka = ucitaj_postavke()

    assert postavke == Postavke()
    assert poruka is not None
    assert "postavke.json.pokvaren" in poruka
    assert (mapa / "postavke.json.pokvaren").exists()


# --- mjesto ---


def test_mjesto_u_praznom_popisu_je_prvo() -> None:
    assert mjesto([], 100) == 0


def test_mjesto_jednaki_bodovi_idu_iza() -> None:
    assert mjesto(popis(900, 800, 800), 800) == 3


def test_mjesto_najbolji_rezultat() -> None:
    assert mjesto(popis(900, 800), 1000) == 0


def test_mjesto_izmedu() -> None:
    assert mjesto(popis(900, 800, 700), 850) == 1


def test_mjesto_u_popisu_kraćem_od_deset_uvijek_ulazi() -> None:
    assert mjesto(popis(900, 800, 700), 1) == 3


def test_mjesto_deseto_je_jos_dobro() -> None:
    rekordi = popis(*range(1000, 1000 - 9 * 10, -10))
    assert len(rekordi) == NAJVISE - 1
    assert mjesto(rekordi, 1) == 9


def test_mjesto_ne_ulazi_ako_je_deset_boljih() -> None:
    rekordi = popis(*range(1000, 1000 - 10 * 10, -10))
    assert len(rekordi) == NAJVISE
    assert mjesto(rekordi, 900) is None


def test_mjesto_jednak_desetom_ne_ulazi() -> None:
    rekordi = popis(*range(1000, 1000 - 10 * 10, -10))
    najslabiji = rekordi[-1].bodovi
    assert mjesto(rekordi, najslabiji) is None


# --- dodaj ---


def test_dodaj_umece_na_mjesto() -> None:
    novi = rekord(850, "NOVI")
    rezultat, pozicija = dodaj(popis(900, 800), novi)
    assert pozicija == 1
    assert [r.bodovi for r in rezultat] == [900, 850, 800]
    assert rezultat[1] is novi


def test_dodaj_ne_mijenja_original() -> None:
    original = popis(900, 800)
    dodaj(original, rekord(850))
    assert [r.bodovi for r in original] == [900, 800]


def test_dodaj_reze_na_deset() -> None:
    rekordi = popis(*range(1000, 1000 - 10 * 10, -10))
    rezultat, pozicija = dodaj(rekordi, rekord(995))
    assert pozicija == 1
    assert len(rezultat) == NAJVISE
    assert rezultat[-1].bodovi == 920


def test_dodaj_prekratak_rezultat_vraca_isti_popis() -> None:
    rekordi = popis(*range(1000, 1000 - 10 * 10, -10))
    rezultat, pozicija = dodaj(rekordi, rekord(1))
    assert pozicija is None
    assert rezultat == rekordi


def test_dodaj_na_prvo_mjesto_nije_none() -> None:
    # mjesto 0 je "false" u Pythonu: ne smije se zamijeniti s "ne ulazi"
    rezultat, pozicija = dodaj([], rekord(100))
    assert pozicija == 0
    assert len(rezultat) == 1


# --- normaliziraj_ime ---


@pytest.mark.parametrize(
    ("ulaz", "izlaz"),
    [
        ("  luka   dakić ", "LUKA DAKIĆ"),
        ("ana", "ANA"),
        ("a\tb\nc", "A B C"),
        ("ćiro šišmiš", "ĆIRO ŠIŠMIŠ"),
    ],
)
def test_normaliziraj_ime(ulaz: str, izlaz: str) -> None:
    assert normaliziraj_ime(ulaz) == izlaz


@pytest.mark.parametrize("ulaz", ["", "   ", "\t\n"])
def test_prazno_ime_postaje_zadano(ulaz: str) -> None:
    assert normaliziraj_ime(ulaz) == ANONIMNO


def test_ime_se_skracuje_na_dvadeset_znakova() -> None:
    assert normaliziraj_ime("a" * 50) == "A" * 20
