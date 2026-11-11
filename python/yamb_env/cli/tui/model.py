"""Model partije za sučelje v2: YambEnv, kursor i zadržane kockice, bez Textuala."""

from dataclasses import dataclass
from typing import Any

from yamb_env import scoring
from yamb_env.actions import STUPCI, announce, decode, reroll, write
from yamb_env.cli.play import CommandError, explain_illegal, parse_command
from yamb_env.env import YambEnv
from yamb_env.render import RETCI
from yamb_env.render import STUPCI as NAZIVI_STUPACA

PRAVILA = (
    "Zbroj kockica s brojem 1.",
    "Zbroj kockica s brojem 2.",
    "Zbroj kockica s brojem 3.",
    "Zbroj kockica s brojem 4.",
    "Zbroj kockica s brojem 5.",
    "Zbroj kockica s brojem 6.",
    "Zbroj svih 5 kockica. Srednji dio stupca = (max − min) × broj jedinica.",
    "Zbroj svih 5 kockica. Srednji dio stupca = (max − min) × broj jedinica.",
    "Dva para različitih brojeva: zbroj te 4 kockice + 10.",
    "Tri iste: zbroj te 3 kockice + 20.",
    "Mala skala 1–5 vrijedi 45, velika 2–6 vrijedi 50.",
    "Tri iste i par drugog broja: zbroj svih 5 + 40.",
    "Četiri iste: zbroj te 4 kockice + 50.",
    "Pet istih: zbroj svih 5 + 60.",
)
O_STUPCU = (
    "Dolje se puni redom, od 1 prema yambu.",
    "Gore se puni redom, od yamba prema 1.",
    "Slobodna se puni bilo kojim redom.",
    "Najava: nakon 1. bacanja najaviš redak i onda moraš upisati baš njega.",
)
NEMA = (
    "jedinica",
    "dvica",
    "trica",
    "četvorki",
    "petica",
    "šestica",
    "",
    "",
    "dva para",
    "tri iste",
    "skale",
    "fulla",
    "četiri iste",
    "pet istih",
)


@dataclass(frozen=True)
class Upis:
    stupac: int
    redak: int
    bodovi: int
    bonus: bool  # upis je stupcu upravo donio bonus +30
    kraj: bool  # ovo je bio 56. upis


@dataclass(frozen=True)
class OpisPolja:
    naslov: str  # "FULL · slobodna"
    stanje: str  # "dopušteno", "najava", "popunjeno" ili "nije dopušteno"
    bodovi: int | None  # koliko bi upis donio (dopušteno) ili što je upisano (popunjeno)
    pravilo: str
    izracun: str | None  # samo za prazno polje
    razlog: str | None  # samo za nedopušteno prazno polje
    napomena: str  # rečenica o stupcu ili o najavi
    tipke: str


def izracun(redak: int, kockice: list[int]) -> str:
    """Izračun bodova polja s trenutnim kockicama, tekstom iz §Kućica."""
    s = scoring.score(redak, kockice)

    # broj[v] = koliko kockica ima vrijednost v (indeks 0 se ne koristi)
    broj = [0] * 7
    for kockica in kockice:
        broj[kockica] += 1

    sortirane = sorted(kockice)
    zbroj_kockica = "+".join(str(k) for k in sortirane)
    nema = f"nema {NEMA[redak]} → 0"

    if redak <= 5:
        v = redak + 1
        if broj[v] > 0:
            return f"{broj[v]} × {v} = {s}"
        return nema

    if redak == 6 or redak == 7:
        return f"{zbroj_kockica} = {s}"

    if redak == 8:
        parovi = []
        for v in range(1, 7):
            if broj[v] >= 2:
                parovi.append(v)
        if s > 0 and len(parovi) == 2:
            a, b = parovi
            return f"{a}+{a} + {b}+{b} + 10 = {s}"
        return nema

    if redak == 9 or redak == 12:
        if redak == 9:
            koliko = 3
            dodatak = 20
        else:
            koliko = 4
            dodatak = 50
        for v in range(1, 7):
            if broj[v] >= koliko:
                iste = "+".join([str(v)] * koliko)
                return f"{iste} + {dodatak} = {s}"
        return nema

    if redak == 10:
        if s == 45:
            return "mala skala 1–5 = 45"
        if s == 50:
            return "velika skala 2–6 = 50"
        return nema

    # full (11) i yamb (13)
    if s == 0:
        return nema
    if redak == 11:
        dodatak = 40
    else:
        dodatak = 60
    return f"{zbroj_kockica} + {dodatak} = {s}"


def opis_poteza(obs_prije: dict[str, Any], akcija: int, obs_poslije: dict[str, Any]) -> str:
    """Rečenica za redak Zadnje, `yamb watch` i poteze protivnika (CLI-03)."""
    # Maska ponovnog bacanja: uključen bit i znači da se kockica na poziciji i + 1 baca;
    # npr. maska 17 baca pozicije 1 i 5, a zadržava 2, 3 i 4.
    d = decode(akcija)
    if d.kind == "reroll":
        assert d.mask is not None
        bacene = 0
        zadrzane = []
        for i in range(5):
            if d.mask & (1 << i):
                bacene += 1
            else:
                vrijednost = int(obs_prije["dice"][i])
                zadrzane.append(str(vrijednost))

        nove_kockice = []
        for kockica in obs_poslije["dice"]:
            nove_kockice.append(str(int(kockica)))
        nove = " ".join(nove_kockice)

        if not zadrzane:
            return "bacio sve kockice → " + nove

        if bacene == 1:
            rijec = "kockicu"
        elif bacene <= 4:
            rijec = "kockice"
        else:
            rijec = "kockica"

        res = ",".join(zadrzane)

        return f"zadržao {res} · bacio {bacene} {rijec} → {nove}"
    elif d.kind == "announce":
        assert d.row is not None
        return f"najavio {RETCI[d.row]}"
    else:
        assert d.col is not None
        assert d.row is not None

        bodovi = int(obs_poslije["board"][d.col, d.row])
        ime_retka = RETCI[d.row]
        ime_stupca = STUPCI[d.col]

        return f"upisao {ime_retka} u {ime_stupca}: {bodovi}"


class Igra:
    def __init__(self, seed: int | None, unsorted: bool) -> None:
        self.env = YambEnv(sort_dice=not unsorted)
        self.obs, self.info = self.env.reset(seed=seed)
        self.seed = int(self.info["seed"])
        self.zadrzane = [False] * 5
        self.kursor = (2, 0)
        self.zadnje = ""
        self.zadnji_upis: tuple[int, int] | None = None
        self.gotovo = False

    def _prisilna_najava(self) -> bool:
        """Dolje, gore i slobodna su puni, a najava još nije izabrana."""
        for stupac in range(3):
            for redak in range(14):
                if self.obs["board"][stupac, redak] == -1:
                    return False
        return int(self.obs["announced"]) == -1

    def opis_polja(self) -> OpisPolja:
        """Sadržaj kućice za polje pod kursorom (§Kućica)."""
        c, r = self.kursor
        v = int(self.obs["board"][c, r])
        kockice = self.kockice()
        naslov = f"{RETCI[r].upper()} · {NAZIVI_STUPACA[c]}"

        if v != -1:
            stanje = "popunjeno"
            bodovi = v
        elif self.dopusten_upis(c, r):
            stanje = "dopušteno"
            bodovi = scoring.score(r, kockice)
        elif c == 3 and self.moze_najava(r):
            stanje = "najava"
            bodovi = None
        else:
            stanje = "nije dopušteno"
            bodovi = None

        if v == -1:
            izr = izracun(r, kockice)
        else:
            izr = None

        if stanje == "nije dopušteno":
            razlog = explain_illegal(write(c, r), self.obs)
        else:
            razlog = None

        if stanje == "najava":
            napomena = (
                "Nakon najave do kraja poteza smiješ upisati samo ovo polje. "
                f"Ako ne dobiješ {RETCI[r]}, upisuje se 0."
            )
        else:
            napomena = O_STUPCU[c]

        tipke = []
        if self._prisilna_najava():
            tipke.append("←↑↓→ redak u najavi")
            tipke.append("Enter/N najavi")
        else:
            if stanje == "dopušteno":
                tipke.append(f"Enter upiši {bodovi}")
            if stanje == "najava":
                tipke.append(f"Enter/N najavi {RETCI[r]}")

            if self.moze_bacati():
                tipke.append("1–5 zadrži")
                tipke.append("Space baci")
            else:
                tipke.append("nema više bacanja: odaberi polje")

            tipke.append("←↑↓→ drugo polje")

        tipke.append("? pomoć")

        return OpisPolja(
            naslov, stanje, bodovi, PRAVILA[r], izr, razlog, napomena, " · ".join(tipke)
        )

    def kockice(self) -> list[int]:
        popis = []
        for vrijednost in self.obs["dice"]:
            popis.append(int(vrijednost))
        return popis

    def ukupno(self) -> int:
        zbrojevi = scoring.column_totals(self.obs["board"])
        return int(zbrojevi[:, 4].sum())

    def dopusten_upis(self, stupac: int, redak: int) -> bool:
        return bool(self.info["action_mask"][write(stupac, redak)])

    def moze_najava(self, redak: int) -> bool:
        return bool(self.info["action_mask"][announce(redak)])

    def moze_bacati(self) -> bool:
        # akcije 1–31 su REROLL (svaka maska kockica je jedna akcija)
        for akcija in range(1, 32):
            if self.info["action_mask"][akcija]:
                return True
        return False

    def pomakni(self, dx: int, dy: int) -> None:
        stupac, redak = self.kursor
        stupac = min(3, max(0, stupac + dx))
        redak = min(13, max(0, redak + dy))
        self.kursor = (stupac, redak)

    def _poruka_bez_bacanja(self) -> str:
        """Zašto se ne može bacati: prisilna najava ili već 3/3 bacanja."""
        prva_tri_puna = True
        for stupac in range(3):
            for redak in range(14):
                if self.obs["board"][stupac, redak] == -1:
                    prva_tri_puna = False

        if prva_tri_puna and int(self.obs["announced"]) == -1:
            return "Ostao je samo stupac najava: najprije najavi polje (N)."
        return "Nema više bacanja (već 3/3), upiši rezultat."

    def zadrzi(self, i: int) -> str | None:
        if self.gotovo:
            return None
        if not self.moze_bacati():
            return self._poruka_bez_bacanja()
        self.zadrzane[i] = not self.zadrzane[i]
        return None

    def baci(self) -> str | None:
        if not self.moze_bacati():
            return self._poruka_bez_bacanja()

        # bit i maske je 1 ako se kockica i baca ponovno (1 << i je broj s jedinicom na mjestu i)
        maska = 0
        for i in range(5):
            if not self.zadrzane[i]:
                maska += 1 << i

        if maska == 0:
            return "Sve kockice su zadržane. Pusti barem jednu (1–5) pa baci."

        self._korak(reroll(maska))
        return None

    def primarna(self) -> Upis | str | None:
        """Enter ili klik na polje pod kursorom: najava ili upis."""
        stupac, redak = self.kursor

        if stupac == 3 and self.moze_najava(redak) and int(self.obs["announced"]) == -1:
            akcija = announce(redak)
        else:
            akcija = write(stupac, redak)

        if not self.info["action_mask"][akcija]:
            return explain_illegal(akcija, self.obs)
        return self._korak(akcija)

    def najavi(self) -> str | None:
        """Tipka N: najava retka pod kursorom, bez obzira na stupac kursora."""
        akcija = announce(self.kursor[1])
        if not self.info["action_mask"][akcija]:
            return explain_illegal(akcija, self.obs)
        self._korak(akcija)
        return None

    def naredba(self, tekst: str) -> Upis | str | None:
        """Naredba iz retka `:` (gramatika CLI-01). `?` i `q` obrađuje aplikacija."""
        try:
            akcija = parse_command(tekst, self.obs, self.info["action_mask"])
        except CommandError as e:
            return str(e)
        return self._korak(akcija)

    def _korak(self, akcija: int) -> Upis | None:
        """Odigraj dopuštenu akciju i zapiši rečenicu za redak Zadnje."""
        prije_obs = self.obs
        prije_zbrojevi = scoring.column_totals(prije_obs["board"])

        self._posalji(akcija)
        d = decode(akcija)
        self.zadrzane = [False] * 5
        self.zadnje = opis_poteza(prije_obs, akcija, self.obs)

        if d.kind != "write":
            return None

        assert d.col is not None and d.row is not None
        bodovi = int(self.obs["board"][d.col, d.row])
        self.zadnji_upis = (d.col, d.row)
        poslije = scoring.column_totals(self.obs["board"])
        bonus = prije_zbrojevi[d.col][1] == 0 and poslije[d.col][1] == 30
        return Upis(d.col, d.row, bodovi, bool(bonus), self.gotovo)

    def _posalji(self, akcija: int) -> None:
        """Pošalji akciju okružju i osvježi obs, info i gotovo (IgraVise je mijenja, CLI-03-FE)."""
        self.obs, _, self.gotovo, _, self.info = self.env.step(akcija)
