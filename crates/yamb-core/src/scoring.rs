//! Bodovanje polja i zbrojevi stupca

use std::sync::OnceLock;

use crate::Row;

pub(crate) const MAX_SCORE: [i16; 14] = [5, 10, 15, 20, 25, 30, 30, 30, 32, 38, 50, 68, 74, 90];

/// Zbrojevi jednog stupca (§6 pravila).
#[derive(Copy, Clone, Debug, PartialEq, Eq, Default)]
pub struct ColumnTotals {
    pub upper: i32,
    pub bonus: i32,
    pub middle: i32,
    pub lower: i32,
    pub total: i32,
}

/// Zbrojevi stupca; `-1` je prazno polje i ne broji se.
pub fn column_totals(col: &[i16; 14]) -> ColumnTotals {
    let mut ct = ColumnTotals::default();
    // P34 gornji zbroj
    for &v in &col[0..6] {
        if v != -1 {
            ct.upper += v as i32;
        }
    }
    // P35 bonus
    if ct.upper >= 60 {
        ct.bonus = 30;
    }

    // P36 srednji dio
    let jedinice = col[0];
    let max = col[6];
    let min = col[7];

    if jedinice != -1 && max != -1 && min != -1 {
        let razlika = max - min;
        if razlika > 0 {
            ct.middle = (razlika * jedinice) as i32;
        }
    }

    // P37 donji zbroj
    for &v in &col[8..14] {
        if v != -1 {
            ct.lower += v as i32;
        }
    }

    // P38 zbroj stupca
    ct.total = ct.upper + ct.bonus + ct.middle + ct.lower;

    ct
}

/// Broj različitih multiskupova 5 kockica s vrijednostima 1–6.
const N_MULTISKUPOVA: usize = 252;

/// Unaprijed izračunati bodovi: `bodovi[indeks[ključ]][redak]`.
struct Tablica {
    indeks: [u8; 7776],                  // ključ složenih kockica (baza 6) -> 0..251
    bodovi: [[i16; 14]; N_MULTISKUPOVA], // bodovi po multiskupu i retku
}

static TABLICA: OnceLock<Tablica> = OnceLock::new();

/// Ključ složenih kockica: Σ (d_i − 1)·6^i, u rasponu 0..7776.
fn kljuc(slozene: &[u8; 5]) -> usize {
    // Svaka kockica je jedna znamenka u bazi 6, pa mjesto i ima težinu 6^i.
    // Primjer: [1, 1, 2, 6, 6] → 0·1 + 0·6 + 1·36 + 5·216 + 5·1296 = 7596.
    let mut k = 0;
    let mut tezina = 1;
    for &d in slozene {
        k += (d as usize - 1) * tezina;
        tezina *= 6;
    }
    k
}

/// Tablica bodova; računa se jednom, pri prvom pozivu.
fn tablica() -> &'static Tablica {
    TABLICA.get_or_init(|| {
        let mut t = Tablica {
            indeks: [0; 7776],
            bodovi: [[0; 14]; N_MULTISKUPOVA],
        };

        // Svaka petlja kreće od vrijednosti prethodne, pa je a ≤ b ≤ c ≤ d ≤ e:
        // dobije se svaka složena petorka točno jednom (252 komada).
        let mut i = 0;
        for a in 1..=6 {
            for b in a..=6 {
                for c in b..=6 {
                    for d in c..=6 {
                        for e in d..=6 {
                            let slozene = [a, b, c, d, e];
                            t.indeks[kljuc(&slozene)] = i as u8;
                            for (r, &row) in Row::ALL.iter().enumerate() {
                                t.bodovi[i][r] = score_slow(row, &slozene);
                            }
                            i += 1;
                        }
                    }
                }
            }
        }
        debug_assert_eq!(i, N_MULTISKUPOVA);

        t
    })
}

/// Bodovi koje kockice daju u polju (retku); čitanje iz tablice.
pub fn score(row: Row, dice: &[u8; 5]) -> i16 {
    for &d in dice {
        debug_assert!((1..=6).contains(&d), "kockica izvan 1..=6: {}", d);
    }

    // Bodovi ne ovise o poretku kockica, a tablica zna samo složene petorke.
    let mut slozene = *dice;
    slozene.sort_unstable();

    let t = tablica();
    let multiskup = t.indeks[kljuc(&slozene)] as usize;
    t.bodovi[multiskup][row as usize]
}

/// Bodovi koje kockice daju u polju (retku); izravno računanje, puni tablicu i služi testu.
pub(crate) fn score_slow(row: Row, dice: &[u8; 5]) -> i16 {
    for &d in dice {
        debug_assert!((1..=6).contains(&d), "kockica izvan 1..=6: {}", d);
    }
    // histogram: counts[v] = broj kockica vrijednosti v, counts[0] se ne koristi
    let mut counts = [0; 7];
    for &d in dice {
        counts[d as usize] += 1;
    }

    let zbroj = dice[0] + dice[1] + dice[2] + dice[3] + dice[4];
    if row == Row::Ones
        || row == Row::Twos
        || row == Row::Threes
        || row == Row::Fours
        || row == Row::Fives
        || row == Row::Sixes
    {
        // P23 1-6
        let v = row as usize + 1;
        v as i16 * counts[v] as i16
    } else if row == Row::Max || row == Row::Min {
        // P24, P25 maksimum i minimum
        zbroj as i16
    } else if row == Row::TwoPairs {
        // P26, P32, P33 dva para
        let mut a = 0;
        let mut b = 0;

        for v in (1..=6).rev() {
            if counts[v] >= 2 {
                if a == 0 {
                    a = v;
                } else if b == 0 {
                    b = v;
                }
            }
        }

        if a != 0 && b != 0 {
            2 * a as i16 + 2 * b as i16 + 10
        } else {
            0
        }
    } else if row == Row::Trips {
        // P27, P33 tris
        for v in (1..=6).rev() {
            if counts[v] >= 3 {
                return 3 * v as i16 + 20;
            }
        }
        0
    } else if row == Row::Straight {
        // P28 skala
        if counts[1..=5] == [1, 1, 1, 1, 1] {
            45
        } else if counts[2..=6] == [1, 1, 1, 1, 1] {
            50
        } else {
            0
        }
    } else if row == Row::Full {
        // P29, P33 full
        let mut a = 0;
        let mut b = 0;

        for v in (1..=6).rev() {
            if counts[v] == 3 {
                a = v;
            }
        }
        if a == 0 {
            return 0;
        }
        for v in (1..=6).rev() {
            if counts[v] == 2 {
                b = v;
            }
        }
        if b == 0 {
            return 0;
        }
        3 * a as i16 + 2 * b as i16 + 40
    } else if row == Row::Poker {
        // P30, P33 poker
        let mut a = 0;
        for v in (1..=6).rev() {
            if counts[v] >= 4 {
                a = v;
            }
        }
        if a == 0 {
            return 0;
        }
        4 * a as i16 + 50
    } else if row == Row::Yamb {
        // P31 yamb
        let mut a = 0;
        for v in (1..=6).rev() {
            if counts[v] == 5 {
                a = v;
            }
        }
        if a == 0 {
            return 0;
        }
        5 * a as i16 + 60
    } else {
        0
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn max_score_je_najveci_moguci() {
        let mut najveci = [0i16; 14];
        for i in 0..7776 {
            let mut x = i;
            let mut dice = [0u8; 5];
            for d in &mut dice {
                *d = (x % 6) as u8 + 1;
                x /= 6;
            }
            for (r, &row) in Row::ALL.iter().enumerate() {
                najveci[r] = najveci[r].max(score(row, &dice));
            }
        }
        assert_eq!(najveci, MAX_SCORE);
    }

    /// Tablica daje iste bodove kao izravno računanje za svih 6^5 bacanja
    /// (neslozena uključena, pa se provjerava i slaganje u `score`).
    #[test]
    fn tablica_jednaka_score_slow() {
        for i in 0..7776 {
            let mut x = i;
            let mut dice = [0u8; 5];
            for d in &mut dice {
                *d = (x % 6) as u8 + 1;
                x /= 6;
            }
            for &row in Row::ALL.iter() {
                assert_eq!(
                    score(row, &dice),
                    score_slow(row, &dice),
                    "{dice:?} {row:?}"
                );
            }
        }
    }
}
