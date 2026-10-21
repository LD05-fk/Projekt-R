//! Bodovanje polja i zbrojevi stupca

use crate::Row;

/// Najveći mogući bodovi po retku.
// TODO(CORE-05-BE2): maknuti allow kad ga počne koristiti write_obs_flat
#[allow(dead_code)]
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

/// Bodovi koje kockice daju u polju (retku)
pub fn score(row: Row, dice: &[u8; 5]) -> i16 {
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
    fn gornji_retci() {
        assert_eq!(score(Row::Ones, &[1, 1, 3, 4, 1]), 3);
        assert_eq!(score(Row::Ones, &[2, 3, 4, 5, 6]), 0);
        assert_eq!(score(Row::Fours, &[4, 4, 1, 4, 6]), 12);
        assert_eq!(score(Row::Sixes, &[6, 6, 6, 6, 6]), 30);
        assert_eq!(score(Row::Sixes, &[1, 2, 3, 4, 5]), 0);
    }

    #[test]
    fn max_i_min() {
        assert_eq!(score(Row::Max, &[6, 6, 5, 5, 4]), 26);
        assert_eq!(score(Row::Min, &[1, 1, 2, 1, 1]), 6);
    }

    #[test]
    fn dva_para() {
        assert_eq!(score(Row::TwoPairs, &[4, 4, 1, 1, 6]), 20);
        assert_eq!(score(Row::TwoPairs, &[6, 6, 5, 5, 5]), 32);
        assert_eq!(score(Row::TwoPairs, &[1, 1, 2, 2, 6]), 16);
        assert_eq!(score(Row::TwoPairs, &[2, 2, 2, 2, 5]), 0);
        assert_eq!(score(Row::TwoPairs, &[3, 3, 3, 3, 3]), 0);
        assert_eq!(score(Row::TwoPairs, &[1, 1, 2, 3, 4]), 0);
    }

    #[test]
    fn tris() {
        assert_eq!(score(Row::Trips, &[5, 5, 5, 1, 2]), 35);
        assert_eq!(score(Row::Trips, &[6, 6, 6, 6, 6]), 38);
        assert_eq!(score(Row::Trips, &[1, 1, 2, 2, 3]), 0);
    }

    #[test]
    fn skala() {
        assert_eq!(score(Row::Straight, &[1, 2, 3, 4, 5]), 45);
        assert_eq!(score(Row::Straight, &[6, 4, 2, 5, 3]), 50);
        assert_eq!(score(Row::Straight, &[1, 2, 3, 4, 6]), 0);
        assert_eq!(score(Row::Straight, &[1, 2, 3, 4, 4]), 0);
    }

    #[test]
    fn full() {
        assert_eq!(score(Row::Full, &[1, 1, 1, 2, 2]), 47);
        assert_eq!(score(Row::Full, &[6, 6, 6, 5, 5]), 68);
        assert_eq!(score(Row::Full, &[2, 2, 2, 2, 5]), 0);
        assert_eq!(score(Row::Full, &[4, 4, 4, 4, 4]), 0);
        assert_eq!(score(Row::Full, &[3, 3, 3, 1, 2]), 0);
    }

    #[test]
    fn poker() {
        assert_eq!(score(Row::Poker, &[2, 2, 2, 2, 5]), 58);
        assert_eq!(score(Row::Poker, &[3, 3, 3, 3, 3]), 62);
        assert_eq!(score(Row::Poker, &[6, 6, 6, 5, 5]), 0);
    }

    #[test]
    fn yamb() {
        assert_eq!(score(Row::Yamb, &[1, 1, 1, 1, 1]), 65);
        assert_eq!(score(Row::Yamb, &[6, 6, 6, 6, 6]), 90);
        assert_eq!(score(Row::Yamb, &[6, 6, 6, 6, 5]), 0);
    }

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

    const PRAZNO: [i16; 14] = [-1; 14];

    #[test]
    fn zbrojevi_primjer() {
        assert_eq!(
            column_totals(&[3, 8, 12, 16, 15, 18, 28, 8, 32, 35, 50, 67, 62, 75]),
            ColumnTotals {
                upper: 72,
                bonus: 30,
                middle: 60,
                lower: 321,
                total: 483
            }
        );
    }

    #[test]
    fn zbrojevi_prazan_stupac() {
        assert_eq!(column_totals(&PRAZNO), ColumnTotals::default());
    }

    #[test]
    fn bonus_granica() {
        let mut col = PRAZNO;
        col[..6].copy_from_slice(&[3, 6, 9, 12, 15, 15]);
        let ct = column_totals(&col);
        assert_eq!((ct.upper, ct.bonus, ct.total), (60, 30, 90));

        col[0] = 2;
        let ct = column_totals(&col);
        assert_eq!((ct.upper, ct.bonus, ct.total), (59, 0, 59));
    }

    #[test]
    fn gornji_preskace_prazna() {
        let mut col = PRAZNO;
        col[0] = 3;
        col[1] = 8;
        assert_eq!(column_totals(&col).upper, 11);
    }

    #[test]
    fn srednji_dio() {
        let mut col = PRAZNO;
        col[Row::Ones as usize] = 2;
        col[Row::Max as usize] = 25;
        col[Row::Min as usize] = 10;
        assert_eq!(column_totals(&col).middle, 30);

        // max <= min
        col[Row::Max as usize] = 10;
        col[Row::Min as usize] = 25;
        assert_eq!(column_totals(&col).middle, 0);

        // min prazan
        col[Row::Max as usize] = 25;
        col[Row::Min as usize] = -1;
        assert_eq!(column_totals(&col).middle, 0);

        // jedinice upisane kao 0
        col[Row::Ones as usize] = 0;
        col[Row::Min as usize] = 10;
        assert_eq!(column_totals(&col).middle, 0);
    }

    #[test]
    fn donji_zbroj() {
        let mut col = PRAZNO;
        col[Row::TwoPairs as usize] = 32;
        col[Row::Yamb as usize] = 90;
        col[Row::Full as usize] = 0;
        let ct = column_totals(&col);
        assert_eq!((ct.lower, ct.total), (122, 122));
    }
}
