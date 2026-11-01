"""Boje teme Arkadni NES (dokumentacija/07-dashboard-i-terminal.md §Boje)."""

POZADINA = "#08080f"
PLOHA = "#11111f"
TEKST = "#eceaf8"
PRIGUSENO = "#6f6d92"
OKVIR = "#33325a"
DOLJE = "#22d3ee"
GORE = "#ff8a1f"
SLOBODNA = "#4ade80"
NAJAVA = "#c084fc"
BODOVI = "#ffd23f"
GRESKA = "#ff4d5e"
TINTA = "#08080f"
SVIJETLO = "#ffffff"

BOJE_STUPACA = (DOLJE, GORE, SLOBODNA, NAJAVA)


def pomijesaj(a: str, b: str, t: float) -> str:
    """Boja između `a` i `b` (heks `#rrggbb`): t = 0 daje a, t = 1 daje b."""
    r1 = int(a[1:3], 16)
    g1 = int(a[3:5], 16)
    b1 = int(a[5:7], 16)

    r2 = int(b[1:3], 16)
    g2 = int(b[3:5], 16)
    b2 = int(b[5:7], 16)

    r = round(r1 * (1 - t) + r2 * t)
    g = round(g1 * (1 - t) + g2 * t)
    p = round(b1 * (1 - t) + b2 * t)

    return f"#{r:02x}{g:02x}{p:02x}"


def boja_sirene(osnovna: str, k: int, sirina: int, t: float) -> str:
    """Boja pozadine k-tog znaka odabranog polja širine `sirina` u trenutku t (sekunde)."""
    # Formula iz §Kursor: jedan prolaz traje 1,2 s, odsjaj ide lijevo → desno → lijevo.
    faza = (t / 1.2) % 2
    if faza <= 1:
        p = faza
    else:
        p = 2 - faza

    svjetlina = max(0, 1 - abs(k - p * (sirina - 1)) / 4)
    svijetla = pomijesaj(osnovna, "#ffffff", 0.45)

    return pomijesaj(osnovna, svijetla, svjetlina)
