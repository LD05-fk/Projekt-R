//! Integracijski testovi CORE-02: bodovanje polja i zbrojevi stupca.
//! Tri neovisne razine: tablica primjera iz dokumentacija/01-pravila.md §8,
//! svojstveni testovi (proptest) i iscrpna provjera svih 7776 bacanja drugim algoritmom.

use proptest::prelude::*;
use serde::Deserialize;

use yamb_core::scoring::{ColumnTotals, column_totals, score};
use yamb_core::testing::MAX_SCORE;
use yamb_core::{RULES_VERSION, Row};

#[derive(Deserialize)]
struct Cases {
    rules_version: String,
    score_cases: Vec<ScoreCase>,
    column_cases: Vec<ColumnCase>,
}

#[derive(Deserialize)]
struct ScoreCase {
    id: String,
    dice: [u8; 5],
    row: u8,
    expected: i16,
    source: String,
}

#[derive(Deserialize)]
struct ColumnCase {
    id: String,
    column: [i16; 14],
    expected: Expected,
    source: String,
}

#[derive(Deserialize)]
struct Expected {
    upper: i32,
    bonus: i32,
    middle: i32,
    lower: i32,
    total: i32,
}

fn cases() -> Cases {
    serde_json::from_str(include_str!("data/scoring_cases.json"))
        .expect("tests/data/scoring_cases.json nije ispravan")
}

// ---------- tablični ----------

#[test]
fn bodovanje_iz_tablice() {
    let c = cases();
    assert_eq!(c.rules_version, RULES_VERSION);
    for s in &c.score_cases {
        let row = Row::try_from(s.row).expect("row 0-13");
        assert_eq!(
            score(row, &s.dice),
            s.expected,
            "{} ({}): {:?} {:?}",
            s.id,
            s.source,
            row,
            s.dice
        );
    }
}

#[test]
fn zbrojevi_iz_tablice() {
    for s in &cases().column_cases {
        let e = &s.expected;
        assert_eq!(
            column_totals(&s.column),
            ColumnTotals {
                upper: e.upper,
                bonus: e.bonus,
                middle: e.middle,
                lower: e.lower,
                total: e.total
            },
            "{} ({}): {:?}",
            s.id,
            s.source,
            s.column
        );
    }
}

#[test]
fn tablica_sadrzi_sve_primjere() {
    // §8 ima B1-B71 i S1-S15
    let c = cases();
    assert!(c.score_cases.len() >= 71, "{}", c.score_cases.len());
    assert!(c.column_cases.len() >= 15, "{}", c.column_cases.len());
}

// ---------- svojstveni ----------

fn kockice() -> impl Strategy<Value = [u8; 5]> {
    prop::array::uniform5(1u8..=6)
}

/// Stupac u kojem je svako polje prazno (-1) ili 0..=MAX_SCORE[r]
fn stupac() -> impl Strategy<Value = [i16; 14]> {
    prop::array::uniform14(any::<u16>()).prop_map(|raw| {
        let mut col = [0i16; 14];
        for r in 0..14 {
            col[r] = (raw[r] % (MAX_SCORE[r] as u16 + 2)) as i16 - 1;
        }
        col
    })
}

fn svi(dice: &[u8; 5]) -> [i16; 14] {
    Row::ALL.map(|row| score(row, dice))
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(10_000))]

    #[test]
    fn permutacija_ne_mijenja_bodove(
        (dice, perm) in kockice().prop_flat_map(|d| (Just(d), Just(d.to_vec()).prop_shuffle()))
    ) {
        let perm: [u8; 5] = perm.try_into().unwrap();
        prop_assert_eq!(svi(&dice), svi(&perm), "{:?} / {:?}", dice, perm);
    }

    #[test]
    fn gornji_max_min_zbroj(dice in kockice()) {
        let zbroj: i16 = dice.iter().map(|&d| d as i16).sum();
        let s = svi(&dice);
        prop_assert_eq!(s[0..6].iter().sum::<i16>(), zbroj);
        prop_assert_eq!(s[Row::Max as usize], zbroj);
        prop_assert_eq!(s[Row::Min as usize], zbroj);
    }

    #[test]
    fn rasponi(dice in kockice()) {
        let s = svi(&dice);
        let u = |row: Row, lo: i16, hi: i16| {
            let v = s[row as usize];
            v == 0 || (lo..=hi).contains(&v)
        };
        prop_assert!(u(Row::Trips, 23, 38), "{:?}", s);
        prop_assert!(u(Row::TwoPairs, 16, 32), "{:?}", s);
        prop_assert!(u(Row::Full, 47, 68), "{:?}", s);
        prop_assert!(u(Row::Poker, 54, 74), "{:?}", s);
        prop_assert!(u(Row::Yamb, 65, 90), "{:?}", s);
        prop_assert!([0, 45, 50].contains(&s[Row::Straight as usize]), "{:?}", s);
        for r in 0..14 {
            prop_assert!(s[r] <= MAX_SCORE[r], "{:?}: {} > {}", Row::ALL[r], s[r], MAX_SCORE[r]);
        }
    }

    #[test]
    fn implikacije(dice in kockice()) {
        let s = svi(&dice);
        let b = |row: Row| s[row as usize];
        let mut razlicite = dice.to_vec();
        razlicite.sort();
        razlicite.dedup();

        if b(Row::Yamb) > 0 {
            prop_assert!(b(Row::Poker) > 0 && b(Row::Trips) > 0, "{:?}", s);
            prop_assert!(b(Row::Full) == 0 && b(Row::TwoPairs) == 0, "{:?}", s);
        }
        if b(Row::Poker) > 0 {
            prop_assert!(b(Row::Trips) > 0, "{:?}", s);
            prop_assert!(b(Row::TwoPairs) == 0 && b(Row::Full) == 0, "{:?}", s);
        }
        if b(Row::Full) > 0 {
            prop_assert_eq!(razlicite.len(), 2);
            prop_assert!(b(Row::Trips) > 0 && b(Row::TwoPairs) > 0, "{:?}", s);
        }
        if b(Row::Straight) > 0 {
            prop_assert_eq!(razlicite.len(), 5);
            for row in [Row::TwoPairs, Row::Trips, Row::Full, Row::Poker, Row::Yamb] {
                prop_assert_eq!(b(row), 0, "{:?}", row);
            }
        }
    }

    #[test]
    fn zbrojevi_svojstva(col in stupac()) {
        let ct = column_totals(&col);
        prop_assert_eq!(ct.total, ct.upper + ct.bonus + ct.middle + ct.lower);
        prop_assert!(ct.bonus == 0 || ct.bonus == 30);
        prop_assert!(ct.middle >= 0);

        // prazna polja se ponašaju kao 0, osim što srednji dio čeka 1, max i min
        let nule = col.map(|v| v.max(0));
        let cn = column_totals(&nule);
        prop_assert_eq!((ct.upper, ct.bonus, ct.lower), (cn.upper, cn.bonus, cn.lower));
        let srednji_prazan = [Row::Ones, Row::Max, Row::Min]
            .iter()
            .any(|&r| col[r as usize] == -1);
        if srednji_prazan {
            prop_assert_eq!(ct.middle, 0);
        } else {
            prop_assert_eq!(ct.middle, cn.middle);
        }
    }
}

// ---------- iscrpni ----------

/// Svih 6^5 uređenih bacanja (broj i u bazi 6)
fn sva_bacanja() -> impl Iterator<Item = [u8; 5]> {
    (0..7776u32).map(|i| {
        let mut x = i;
        let mut dice = [0u8; 5];
        for d in &mut dice {
            *d = (x % 6) as u8 + 1;
            x /= 6;
        }
        dice
    })
}

/// Bodovi drugim algoritmom: pretraga po indeksima kockica, bez histograma
fn ocekivano(row: Row, d: &[u8; 5]) -> i16 {
    let v = |i: usize| d[i] as i16;
    let zbroj: i16 = (0..5).map(v).sum();
    let mut najbolje = 0;
    match row {
        Row::Ones | Row::Twos | Row::Threes | Row::Fours | Row::Fives | Row::Sixes => {
            let t = row as i16 + 1;
            (0..5).map(v).filter(|&x| x == t).sum()
        }
        Row::Max | Row::Min => zbroj,
        Row::TwoPairs => {
            // disjunktni parovi indeksa {i,j} i {k,l}
            for i in 0..5 {
                for j in i + 1..5 {
                    for k in 0..5 {
                        for l in k + 1..5 {
                            let disjunktni = k != i && k != j && l != i && l != j;
                            if disjunktni && d[i] == d[j] && d[k] == d[l] && d[i] != d[k] {
                                najbolje = najbolje.max(2 * v(i) + 2 * v(k) + 10);
                            }
                        }
                    }
                }
            }
            najbolje
        }
        Row::Trips => {
            for i in 0..5 {
                for j in i + 1..5 {
                    for k in j + 1..5 {
                        if d[i] == d[j] && d[j] == d[k] {
                            najbolje = najbolje.max(3 * v(i) + 20);
                        }
                    }
                }
            }
            najbolje
        }
        Row::Straight => {
            let mut s = *d;
            s.sort();
            match s {
                [1, 2, 3, 4, 5] => 45,
                [2, 3, 4, 5, 6] => 50,
                _ => 0,
            }
        }
        Row::Full => {
            // trojka {i,j,k}, ostala dva indeksa su par
            for i in 0..5 {
                for j in i + 1..5 {
                    for k in j + 1..5 {
                        let par: Vec<usize> =
                            (0..5).filter(|&x| x != i && x != j && x != k).collect();
                        let trojka = d[i] == d[j] && d[j] == d[k];
                        if trojka && d[par[0]] == d[par[1]] && d[par[0]] != d[i] {
                            return zbroj + 40;
                        }
                    }
                }
            }
            0
        }
        Row::Poker => {
            // četvorka = svi indeksi osim jednog
            for m in 0..5 {
                let cet: Vec<usize> = (0..5).filter(|&x| x != m).collect();
                if cet.iter().all(|&x| d[x] == d[cet[0]]) {
                    najbolje = najbolje.max(4 * v(cet[0]) + 50);
                }
            }
            najbolje
        }
        Row::Yamb => {
            if d.iter().all(|&x| x == d[0]) {
                5 * v(0) + 60
            } else {
                0
            }
        }
    }
}

#[test]
fn iscrpno_drugi_algoritam() {
    for dice in sva_bacanja() {
        for row in Row::ALL {
            assert_eq!(
                score(row, &dice),
                ocekivano(row, &dice),
                "{:?} {:?}",
                row,
                dice
            );
        }
    }
}

#[test]
fn iscrpno_broj_nenultih() {
    let mut nenulti = [0u32; 14];
    for dice in sva_bacanja() {
        for row in Row::ALL {
            if score(row, &dice) > 0 {
                nenulti[row as usize] += 1;
            }
        }
    }
    // kombinatorika, npr. tris = 6 · (C(5,3)·25 + C(5,4)·5 + 1) = 1656
    let ocekivani = [
        (Row::TwoPairs, 2100),
        (Row::Trips, 1656),
        (Row::Straight, 240),
        (Row::Full, 300),
        (Row::Poker, 156),
        (Row::Yamb, 6),
    ];
    for (row, n) in ocekivani {
        assert_eq!(nenulti[row as usize], n, "{:?}", row);
    }
}
