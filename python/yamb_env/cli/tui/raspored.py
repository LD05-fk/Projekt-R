"""Geometrija ploče i kockica za terminal od 120 × 46 znakova (§Veličine terminala)."""

OZNAKA = 13  # širina stupca s nazivima redaka
STUPAC = 10  # širina jednog stupca ploče
VISINA_POLJA = 2  # svako polje ploče ima 2 retka
RAZMAK = 4  # razmak između ploče i desnog stupca
SIRINA_KOCKICE = 9  # širina jedne velike kockice u znakovima


def redci_ploce() -> list[tuple[str, int]]:
    """Redci ploče odozgo: ("crta", -1), ("naslov", -1), ("polje", redak 0–13),
    ("zbroj", indeks iz column_totals: 0 gornji, 1 bonus, 2 srednji, 3 donji) i ("ukupno", 4).

    Ista lista služi za crtanje (Ploca.render) i za pogađanje mišem (Ploca.celija_na).
    """

    redci = [("crta", -1), ("naslov", -1), ("crta", -1)]

    for polje in range(6):
        redci.append(("polje", polje))
    redci.append(("zbroj", 0))
    redci.append(("zbroj", 1))
    redci.append(("crta", -1))

    for polje in range(6, 8):
        redci.append(("polje", polje))
    redci.append(("zbroj", 2))
    redci.append(("crta", -1))

    for polje in range(8, 14):
        redci.append(("polje", polje))
    redci.append(("zbroj", 3))

    redci.append(("crta", -1))
    redci.append(("ukupno", 4))
    redci.append(("crta", -1))

    return redci
