"""Kodiranje akcija, isto kao u Rust jezgri (yamb-core/src/types.rs).

Svaka akcija je cijeli broj od 0 do 101 (N_ACTIONS = 102):

    =========  ==================  ======================================
    Akcija     Vrsta               Značenje
    =========  ==================  ======================================
    1 – 31     REROLL              maska kockica za ponovno bacanje,
                                   bit i = kockica i (0 se nikad ne smije)
    32 – 87    WRITE               upis u polje: 32 + col·14 + row
    88 – 101   ANNOUNCE            najava retka: 88 + row
    =========  ==================  ======================================

Stupci (col): 0 dolje, 1 gore, 2 slobodno, 3 najava.

Retci (row): 0–5 jedinice do šestice, 6 max, 7 min, 8 dva para, 9 tris,
10 skala, 11 full, 12 poker, 13 yamb.

Primjeri: 59 = WRITE(gore, yamb), 83 = WRITE(najava, tris),
97 = ANNOUNCE(tris).
"""
