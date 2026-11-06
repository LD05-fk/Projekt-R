"""Sličice YAMB! animacija kao mreže znakova s bojama (§YAMB! animacija)."""

import math
import os
import random
from typing import Any, Protocol

from yamb_env.cli.tui.boje import POZADINA, pomijesaj

Znak = tuple[str, str]
Mreza = list[list[Znak | None]]

PALETA = ("#22d3ee", "#3b82f6", "#c084fc", "#ff4d5e", "#ff8a1f", "#ffd23f", "#4ade80", "#22d3ee")
NEON = ("#22d3ee", "#c084fc", "#ff4fd8", "#c084fc", "#22d3ee")
TETRIS = ("#22d3ee", "#ffd23f", "#c084fc", "#4ade80", "#ff4d5e")
ZNAKOVI = "▖▗▘▙▚▛▜▝▞▟▓▒░#%&@$*+="
MALI_YAMB = ("▀▄▀ ▄▀█ █▀▄▀█ █▄▄ █", " █  █▀█ █ ▀ █ █▄█ ▄")
TRAJANJE_MS = 5600

BLOK = (
    "███   ███   ▄█████▄   ▄███▄ ▄███▄  ████████▄   ███",
    "███   ███  ███   ███  ███ ███ ███  ███    ███  ███",
    "▀███▄███▀  ███   ███  ███ ███ ███  ███   ▄██▀  ███",
    "  ▀███▀    █████████  ███ ▀█▀ ███  ████████    ███",
    "   ███     ███   ███  ███     ███  ███   ▀██▄  ▀█▀",
    "   ███     ███   ███  ███     ███  ███    ███",
    "   ▀█▀     ▀█▀   ▀█▀  ▀█▀     ▀█▀  ████████▀   ▀█▀",
)

SJENA = (
    "██╗   ██╗ █████╗ ███╗   ███╗██████╗ ██╗",
    "╚██╗ ██╔╝██╔══██╗████╗ ████║██╔══██╗██║",
    " ╚████╔╝ ███████║██╔████╔██║██████╔╝██║",
    "  ╚██╔╝  ██╔══██║██║╚██╔╝██║██╔══██╗╚═╝",
    "   ██║   ██║  ██║██║ ╚═╝ ██║██████╔╝██╗",
    "   ╚═╝   ╚═╝  ╚═╝╚═╝     ╚═╝╚═════╝ ╚═╝",
)

PIKSELI = {
    "Y": ("X...X", "X...X", ".X.X.", "..X..", "..X..", "..X..", "..X.."),
    "A": (".XXX.", "X...X", "X...X", "XXXXX", "X...X", "X...X", "X...X"),
    "M": ("X...X", "XX.XX", "X.X.X", "X.X.X", "X...X", "X...X", "X...X"),
    "B": ("XXXX.", "X...X", "X...X", "XXXX.", "X...X", "X...X", "XXXX."),
    "!": ("X", "X", "X", "X", "X", ".", "X"),
}

RAKETE = ((12, 4, 350), (47, 3, 800), (30, 11, 1250), (21, 2, 1850), (40, 10, 2350))


def animacije_ukljucene() -> bool:
    return os.environ.get("TEXTUAL_ANIMATIONS", "full") != "none"


def paleta(u: float, boje: tuple[str, ...] = PALETA) -> str:
    """Boja na mjestu u ∈ [0, 1) (ciklički) između susjednih boja popisa."""
    u = u % 1
    polozaj = u * (len(boje) - 1)
    i = min(int(polozaj), len(boje) - 2)
    udio = polozaj - i
    return pomijesaj(boje[i], boje[i + 1], udio)


def prazna(sirina: int, visina: int) -> Mreza:
    popis = []
    for _ in range(visina):
        dio: list[Znak | None] = []
        for _ in range(sirina):
            dio.append(None)
        popis.append(dio)
    return popis


def stavi(m: Mreza, x: float, y: float, znak: str, boja: str) -> None:
    stupac = round(x)
    redak = round(y)
    if 0 <= redak < len(m) and 0 <= stupac < len(m[redak]):
        m[redak][stupac] = (znak, boja)


def znakovi(crtez: tuple[str, ...]) -> list[tuple[int, int, str]]:
    popis = []
    for y, redak in enumerate(crtez):
        for x, znak in enumerate(redak):
            if znak != " ":
                popis.append((x, y, znak))
    return popis


TOCKICE = {
    1: (4,),
    2: (0, 8),
    3: (0, 4, 8),
    4: (0, 2, 6, 8),
    5: (0, 2, 4, 6, 8),
    6: (0, 2, 3, 5, 6, 8),
}


def velika_kockica(v: int) -> list[str]:
    """Pet redaka velike kockice, npr. za 5: ╭───────╮ │ ●   ● │ │   ●   │ │ ●   ● │ ╰───────╯."""
    redci = ["╭" + "─" * 7 + "╮"]
    for m in range(3):
        znakovi = []
        for s in range(3):
            mjesto = m * 3 + s
            if mjesto in TOCKICE[v]:
                znakovi.append("●")
            else:
                znakovi.append(" ")
        redak = "│ " + " ".join(znakovi) + " │"
        redci.append(redak)
    redci.append("╰" + "─" * 7 + "╯")
    return redci


class Dizajn(Protocol):
    ime: str
    sirina: int
    visina: int

    def pripremi(self, broj: int, rng: random.Random) -> Any: ...

    def slicica(self, t: float, stanje: Any) -> Mreza: ...


class Blok:
    ime, sirina, visina = "Blok", 50, 7

    def pripremi(self, broj: int, rng: random.Random) -> Any:
        efekt = rng.choice(("kiša", "dešifriranje", "snop"))
        popis_znakova = []
        for x, y, znak in znakovi(BLOK):
            popis_znakova.append((x, y, znak, rng.random()))
        return {"efekt": efekt, "znakovi": popis_znakova, "rng": rng}

    def slicica(self, t: float, stanje: Any) -> Mreza:
        otkrivanje_ms = 1600
        mreza = prazna(50, 7)
        efekt = stanje["efekt"]

        for x, y, znak, slucajno in stanje["znakovi"]:
            if efekt == "kiša":
                kada = slucajno * 0.8 * otkrivanje_ms
            elif efekt == "dešifriranje":
                kada = (x / 50 * 0.6 + slucajno * 0.4) * otkrivanje_ms
            else:
                kada = (x + 2.2 * y) / (50 + 2.2 * 7) * otkrivanje_ms

            if t >= kada:
                if t - kada < 120:
                    boja = "#ffffff"
                else:
                    boja = paleta(x / 50 * 0.7 + (t - otkrivanje_ms) / 2600)
                stavi(mreza, x, y, znak, boja)

            elif efekt == "kiša":
                redak_pada = math.floor(y - (kada - t) / 45)
                if redak_pada >= 0 and mreza[redak_pada][x] is None:
                    boja = pomijesaj(paleta(x / 50 * 0.7), POZADINA, 0.55)
                    stavi(mreza, x, redak_pada, "█", boja)
            elif efekt == "dešifriranje":
                rng = stanje["rng"]
                nasumican_znak = rng.choice(ZNAKOVI)
                boja = pomijesaj(paleta(rng.random()), POZADINA, 0.35)
                stavi(mreza, x, y, nasumican_znak, boja)
            elif kada - t < 260:
                stavi(mreza, x, y, "▓", "#ffffff")

        return mreza


class NeonSjena:
    ime, sirina, visina = "Neon sjena", 39, 9

    def pripremi(self, broj: int, rng: random.Random) -> Any:
        return znakovi(SJENA)

    def slicica(self, t: float, stanje: Any) -> Mreza:
        mreza = prazna(39, 9)

        for x, y, znak in stanje:
            kada = x / 39 * 1100 + y * 40
            if t < kada:
                continue

            pomak = math.ceil(3 * (1 - (t - kada) / 280))
            if pomak < 0:
                pomak = 0
            red = y + 1 + pomak

            osnovna_boja = paleta(x / 39 * 0.8 - t / 2200, NEON)
            if znak in "╗╔═║╚╝":
                boja = pomijesaj(osnovna_boja, POZADINA, 0.6)
            elif t - kada < 90:
                boja = "#ffffff"
            else:
                boja = osnovna_boja

            stavi(mreza, x, red, znak, boja)
        return mreza


class Tetris:
    ime, sirina, visina = "Tetris", 50, 8

    def pripremi(self, broj: int, rng: random.Random) -> Any:
        kvadratici = []
        for indeks_slova, slovo in enumerate("YAMB!"):
            pocetak_slova = 12 * indeks_slova
            for y, redak in enumerate(PIKSELI[slovo]):
                for stupac, znak in enumerate(redak):
                    if znak == "X":
                        kvadratici.append((pocetak_slova + 2 * stupac, y + 1, indeks_slova))

        kvadratici.sort(key=lambda kvadratic: (-kvadratic[1], kvadratic[2], kvadratic[0]))

        trenuci_sjedanja = []
        for redni_broj in range(len(kvadratici)):
            trenuci_sjedanja.append(13 * redni_broj + rng.random() * 60)

        svi_sjeli = 13 * len(kvadratici) + 60
        return {"kvadratici": kvadratici, "kada": trenuci_sjedanja, "K": svi_sjeli}

    def slicica(self, t: float, stanje: Any) -> Mreza:
        mreza = prazna(50, 8)
        svi_sjeli = stanje["K"]

        for redni_broj, (x, y, indeks_slova) in enumerate(stanje["kvadratici"]):
            kada = stanje["kada"][redni_broj]
            boja = TETRIS[indeks_slova]

            if t < kada:
                red = y - (kada - t) / 28
                if red < 0:
                    continue

            else:
                red = y
                if svi_sjeli + 150 <= t < svi_sjeli + 550:
                    faza_bljeska = int((t - (svi_sjeli + 150)) // 100)
                    if faza_bljeska % 2 == 0:
                        boja = "#ffffff"
                elif t >= svi_sjeli + 550:
                    jacina_vala = 0.3 * max(0, math.sin(t / 260 - x / 7))
                    boja = pomijesaj(boja, "#ffffff", jacina_vala)

            stavi(mreza, x, red, "█", boja)
            stavi(mreza, x + 1, red, "█", boja)
        return mreza


class Kockice:
    ime, sirina, visina = "Kockice", 49, 9

    def pripremi(self, broj: int, rng: random.Random) -> Any:
        return {"broj": broj}

    def slicica(self, t: float, stanje: Any) -> Mreza:
        mreza = prazna(49, 9)

        for redni_broj in range(5):
            polazak = 170 * redni_broj
            if t < polazak:
                continue

            napredak = min(1, (t - polazak) / 380)
            x = 10 * redni_broj + round((1 - napredak) ** 2 * 45)

            if napredak < 1:
                lice = (int(t // 60) + redni_broj) % 6 + 1
            else:
                lice = stanje["broj"]

            if t < 1500:
                okvir = paleta(redni_broj / 5)
            else:
                okvir = paleta(redni_broj / 5 + t / 3000)

            y = 1
            if t >= 1500 and math.sin(t / 140 - 0.9 * redni_broj) > 0.85:
                y = 0

            for dy, redak in enumerate(velika_kockica(lice)):
                for dx, znak in enumerate(redak):
                    if znak == "●":
                        stavi(mreza, x + dx, y + dy, "●", "#ffffff")
                    elif znak != " ":
                        stavi(mreza, x + dx, y + dy, znak, okvir)
        ispisano_znakova = int((t - 1400) / 25)
        for redak_natpisa, redak in enumerate(MALI_YAMB):
            for x, znak in enumerate(redak):
                if x < ispisano_znakova and znak != " ":
                    stavi(mreza, 15 + x, 7 + redak_natpisa, znak, paleta(x / 19 - t / 2500))
        return mreza


class Vatromet:
    ime, sirina, visina = "Vatromet", 60, 15

    def pripremi(self, broj: int, rng: random.Random) -> Any:
        rakete = []
        for redni_broj, (x, y, prvi_prasak) in enumerate(RAKETE):
            boja = PALETA[(2 * redni_broj) % len(PALETA)]

            iskre = []
            for iskra in range(18):
                kut = iskra / 18 * 2 * math.pi + rng.random() * 0.3
                brzina = 0.012 + rng.random() * 0.008
                dx = math.cos(kut) * brzina * 2
                dy = math.sin(kut) * brzina
                iskre.append((dx, dy))

            rakete.append((x, y, prvi_prasak, boja, iskre))

        zvjezdice = []
        for _ in range(10):
            zvjezdice.append((rng.randint(14, 45), rng.randint(4, 10), rng.random() * 6))

        return {"rakete": rakete, "zvjezdice": zvjezdice}

    def slicica(self, t: float, stanje: Any) -> Mreza:
        mreza = prazna(60, 15)
        gravitacija = 0.000006

        for ponavljanje in range(3):
            for x, y, prvi_prasak, boja, iskre in stanje["rakete"]:
                prasak = prvi_prasak + 2600 * ponavljanje

                if prasak - 350 <= t < prasak:
                    napredak = (t - (prasak - 350)) / 350
                    stavi(mreza, x, 14 - (14 - y) * napredak, "│", "#ffd23f")
                elif prasak <= t < prasak + 1100:
                    starost_ms = t - prasak
                    udio_zivota = starost_ms / 1100
                    if udio_zivota < 0.3:
                        znak = "*"
                    elif udio_zivota < 0.6:
                        znak = "+"
                    elif udio_zivota < 0.85:
                        znak = "•"
                    else:
                        znak = "·"

                    boja_iskre = pomijesaj(boja, POZADINA, 0.8 * udio_zivota)
                    pad = gravitacija * starost_ms * starost_ms / 2
                    for dx, dy in iskre:
                        stupac_iskre = x + dx * starost_ms
                        redak_iskre = y + dy * starost_ms + pad
                        stavi(mreza, stupac_iskre, redak_iskre, znak, boja_iskre)

        if t >= 1300:
            for redak_natpisa, redak in enumerate(MALI_YAMB):
                for stupac, znak in enumerate(redak):
                    if znak != " ":
                        if t - 1300 < 120:
                            boja = "#ffffff"
                        else:
                            boja = paleta(stupac / 19 + t / 2200)
                        stavi(mreza, 20 + stupac, 7 + redak_natpisa, znak, boja)

            for zvjezdica_x, zvjezdica_y, faza_treptanja in stanje["zvjezdice"]:
                svijetli = math.sin(t / 180 + faza_treptanja) > 0.6
                if svijetli and mreza[zvjezdica_y][zvjezdica_x] is None:
                    stavi(mreza, zvjezdica_x, zvjezdica_y, "·", "#ffffff")
        return mreza


DIZAJNI: tuple[Dizajn, ...] = (Blok(), NeonSjena(), Tetris(), Kockice(), Vatromet())
