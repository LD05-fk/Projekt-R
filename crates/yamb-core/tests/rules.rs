//! Integracijski testovi CORE-03: maska dopuštenih poteza, redoslijed dolje/gore i nedopuštene akcije.
//! Igraju stvarne nizove akcija kroz `step`, provjeravaju primjere iz `01-pravila.md` §8 i
//! uspoređuju masku s referentnom implementacijom napisanom drugim algoritmom.
//! Najavu (indeksi 74–101) provjerava CORE-04-TEST, pa se ovdje gledaju samo indeksi 0–87;
//! od najave se ovdje vidi samo prisilna najava, koja zabranjuje REROLL.

use std::ops::RangeInclusive;

use proptest::prelude::*;

use yamb_core::scoring::score;
use yamb_core::testing::state_from;
use yamb_core::{Action, ActionKind, Column, Config, Error, GameState, Row, StepOutcome};

/// Broj akcija koje provjerava CORE-03 (REROLL 0–31 i WRITE 32–87)
const N: usize = 88;

/// Config s nesortiranim kockicama (ostalo zadano)
fn nesortirane() -> Config {
    Config {
        sort_dice: false,
        ..Config::default()
    }
}

/// Maska 0–87 iz popisa raspona dopuštenih indeksa
fn skup(rasponi: &[RangeInclusive<usize>]) -> [bool; N] {
    let mut m = [false; N];
    for r in rasponi {
        m[r.clone()].fill(true);
    }
    m
}

/// Čitljiv naziv akcije, npr. `33 (dolje Twos)` ili `5 (REROLL 00101)`
fn oznaka(a: usize) -> String {
    match Action::decode(a as u8) {
        Ok(ActionKind::Reroll { mask }) => format!("{a} (REROLL {mask:05b})"),
        Ok(ActionKind::Write { col, row }) => {
            let stupac = match col {
                Column::Down => "dolje",
                Column::Up => "gore",
                Column::Free => "slobodna",
                Column::Announce => "najava",
            };
            format!("{a} ({stupac} {row:?})")
        }
        Ok(ActionKind::Announce { row }) => format!("{a} (ANNOUNCE {row:?})"),
        Err(_) => format!("{a} (neispravna)"),
    }
}

/// Ploča kao tablica 14 × 4, `·` je prazno polje
fn ispis_ploce(board: &[[i16; 14]; 4]) -> String {
    let mut s = format!("{:<9}{:>4}{:>4}{:>4}{:>4}\n", "", "do", "go", "sl", "na");
    for row in Row::ALL {
        s += &format!("{:<9}", format!("{row:?}"));
        for col in board {
            let v = col[row as usize];
            if v == -1 {
                s += &format!("{:>4}", "·");
            } else {
                s += &format!("{v:>4}");
            }
        }
        s += "\n";
    }
    s
}

/// Opis razlike dviju maski: indeksi koji su višak i koji nedostaju, `None` ako su jednake
fn razlika(dobiveno: &[bool], ocekivano: &[bool]) -> Option<String> {
    let visak: Vec<String> = (0..N)
        .filter(|&i| dobiveno[i] && !ocekivano[i])
        .map(oznaka)
        .collect();
    let manjak: Vec<String> = (0..N)
        .filter(|&i| !dobiveno[i] && ocekivano[i])
        .map(oznaka)
        .collect();
    if visak.is_empty() && manjak.is_empty() {
        return None;
    }
    Some(format!(
        "višak (dopušteno, a ne bi smjelo): {visak:?}\nmanjak (nije dopušteno, a trebalo bi): {manjak:?}"
    ))
}

/// Usporedi masku stanja (0–87) s očekivanom; pri padu ispiše ploču, roll i razliku maski
fn provjeri_masku(s: &GameState, ocekivano: &[bool; N], kontekst: &str) {
    let m = s.legal_mask();
    if let Some(r) = razlika(&m[..N], ocekivano) {
        panic!(
            "{kontekst}: maska se razlikuje\nroll: {}\n{r}\nploča:\n{}",
            s.roll(),
            ispis_ploce(s.board())
        );
    }
}

/// Referentna maska 0–87, namjerno drugačija od `rules.rs`: svako polje se gleda zasebno
/// (dolje je dopušteno ako su svi retci iznad popunjeni, gore ako su svi retci ispod popunjeni).
/// Stanje je uvijek bez najave, pa je prisilna najava kad su dolje, gore i slobodna puni.
fn referentna_maska(board: &[[i16; 14]; 4], roll: u8) -> [bool; N] {
    let prisilna = (0..3).all(|c| board[c].iter().all(|&v| v != -1));
    let mut m = [false; N];
    for (a, dopusteno) in m.iter_mut().enumerate() {
        *dopusteno = match Action::decode(a as u8).unwrap() {
            ActionKind::Reroll { mask } => mask != 0 && roll < 3 && !prisilna,
            ActionKind::Write { col, row } => {
                let stupac = &board[col as usize];
                let r = row as usize;
                let prazno = stupac[r] == -1;
                match col {
                    Column::Down => prazno && stupac[..r].iter().all(|&v| v != -1),
                    Column::Up => prazno && stupac[r + 1..].iter().all(|&v| v != -1),
                    Column::Free => prazno,
                    Column::Announce => false,
                }
            }
            ActionKind::Announce { .. } => unreachable!("indeksi 88–101 nisu u N"),
        };
    }
    m
}

// ---------------------------------------------------------------------------
// Scenariji iz specifikacije CORE-03-TEST
// ---------------------------------------------------------------------------

#[test]
fn pocetak_partije() {
    let s = GameState::new(1, nesortirane());
    provjeri_masku(
        &s,
        &skup(&[1..=31, 32..=32, 59..=59, 60..=73]),
        "početak partije",
    );
}

#[test]
fn dolje_redom_od_1_do_yamba() {
    let mut s = GameState::new(1, Config::default());
    for k in 1..=14 {
        s.step(Action(32 + k as u8 - 1)).unwrap();
        // nakon k-tog upisa jedini upis dolje je 32 + k (nakon 14. nijedan)
        let mut ocekivano = skup(&[1..=31, 59..=59, 60..=73]);
        if k < 14 {
            ocekivano[32 + k] = true;
        }
        provjeri_masku(&s, &ocekivano, &format!("nakon {k}. upisa u dolje"));
    }
    assert_eq!(s.filled(), 14);
}

#[test]
fn gore_redom_od_yamba() {
    let mut s = GameState::new(1, Config::default());

    s.step(Action(59)).unwrap();
    provjeri_masku(
        &s,
        &skup(&[1..=31, 32..=32, 58..=58, 60..=73]),
        "nakon gore yamba",
    );

    s.step(Action(58)).unwrap();
    provjeri_masku(
        &s,
        &skup(&[1..=31, 32..=32, 57..=57, 60..=73]),
        "nakon gore pokera",
    );
}

#[test]
fn slobodna_bilo_kojim_redom() {
    let mut s = GameState::new(1, Config::default());
    s.step(Action(69)).unwrap();
    provjeri_masku(
        &s,
        &skup(&[1..=31, 32..=32, 59..=59, 60..=68, 70..=73]),
        "nakon slobodnog trisa",
    );
}

#[test]
fn nakon_treceg_bacanja_samo_upis() {
    let mut s = GameState::new(1, Config::default());
    s.step(Action(1)).unwrap();
    s.step(Action(1)).unwrap();

    assert_eq!(s.roll(), 3);
    provjeri_masku(&s, &skup(&[32..=32, 59..=59, 60..=73]), "3. bacanje");

    let prije = s.clone();
    assert_eq!(s.step(Action(1)), Err(Error::IllegalAction(1)));
    assert_eq!(s, prije);
}

#[test]
fn nedopustena_akcija_ne_mijenja_stanje() {
    let mut s = GameState::new(1, Config::default());
    for a in [0, 33, 46, 74, 87] {
        let prije = s.clone();
        assert_eq!(
            s.step(Action(a)),
            Err(Error::IllegalAction(a)),
            "akcija {a}"
        );
        // usporedba cijelog stanja: ploča, kockice, roll, najava i generator
        assert_eq!(s, prije, "akcija {a}");
    }
}

#[test]
fn neispravna_akcija_ne_mijenja_stanje() {
    let mut s = GameState::new(1, Config::default());
    for a in [102, 255] {
        let prije = s.clone();
        assert_eq!(
            s.step(Action(a)),
            Err(Error::InvalidAction(a)),
            "akcija {a}"
        );
        assert_eq!(s, prije, "akcija {a}");
    }
}

#[test]
fn upis_dva_para() {
    let mut s = state_from(
        1,
        Config::default(),
        [[-1; 14]; 4],
        [6, 6, 5, 5, 5],
        1,
        None,
    );

    let out = s.step(Action(68)).unwrap();

    assert_eq!(
        out,
        StepOutcome {
            reward: 32,
            done: false,
            written: Some((Column::Free, Row::TwoPairs, 32)),
        }
    );
    assert_eq!(s.board()[2][8], 32);
    assert_eq!(s.roll(), 1);
    assert_eq!(s.filled(), 1);
}

#[test]
fn precrtavanje_skale_upisuje_0() {
    // P15 / D18: upis u dopušteno polje i kad kockice ne zadovoljavaju uvjet
    let mut s = state_from(
        1,
        Config::default(),
        [[-1; 14]; 4],
        [1, 2, 3, 4, 6],
        1,
        None,
    );

    let out = s.step(Action(70)).unwrap();

    assert_eq!(out.reward, 0);
    assert_eq!(out.written, Some((Column::Free, Row::Straight, 0)));
    assert_eq!(s.board()[2][10], 0);
    assert_eq!(s.filled(), 1);
    assert!(!s.legal_mask()[70], "upisana 0 je popunjeno polje");
}

#[test]
fn reroll_po_pozicijama_kako_su_pale() {
    let mut s = state_from(1, nesortirane(), [[-1; 14]; 4], [5, 2, 6, 2, 1], 1, None);

    // 17 = 0b10001: bacaju se kockice na pozicijama 0 i 4
    s.step(Action(17)).unwrap();

    let d = s.dice_view();
    assert_eq!(d[1..4], [2, 6, 2], "kockice {d:?}");
    assert!(
        (1..=6).contains(&d[0]) && (1..=6).contains(&d[4]),
        "kockice {d:?}"
    );
    assert_eq!(s.roll(), 2);
}

// ---------------------------------------------------------------------------
// Primjeri dopuštenih upisa iz dokumentacija/01-pravila.md §8 (L1–L12 bez najave)
// ---------------------------------------------------------------------------

const DOLJE: usize = Column::Down as usize;
const GORE: usize = Column::Up as usize;
const SLOBODNA: usize = Column::Free as usize;
const NAJAVA: usize = Column::Announce as usize;

struct PrimjerL {
    id: &'static str,
    /// Popunjena polja: (stupac, raspon redaka); ostala su prazna
    popunjeno: &'static [(usize, RangeInclusive<usize>)],
    roll: u8,
    /// Dopušteni indeksi 0–87
    dopusteno: &'static [RangeInclusive<usize>],
}

/// L7–L10 su primjeri najave i provjerava ih CORE-04-TEST
// `&[60..=73]` je popis raspona, a ne Vec brojeva
#[allow(clippy::single_range_in_vec_init)]
const PRIMJERI_L: &[PrimjerL] = &[
    // početak partije
    PrimjerL {
        id: "L1",
        popunjeno: &[],
        roll: 1,
        dopusteno: &[1..=31, 32..=32, 59..=59, 60..=73],
    },
    // dolje: popunjeni 1–4 → dolje 5
    PrimjerL {
        id: "L2",
        popunjeno: &[(DOLJE, 0..=3)],
        roll: 1,
        dopusteno: &[1..=31, 36..=36, 59..=59, 60..=73],
    },
    // gore: popunjeni yamb i poker, 2. bacanje → gore full
    PrimjerL {
        id: "L3",
        popunjeno: &[(GORE, 12..=13)],
        roll: 2,
        dopusteno: &[1..=31, 32..=32, 57..=57, 60..=73],
    },
    // dolje i gore puni, 3. bacanje → samo slobodna
    PrimjerL {
        id: "L4",
        popunjeno: &[(DOLJE, 0..=13), (GORE, 0..=13)],
        roll: 3,
        dopusteno: &[60..=73],
    },
    // slobodna: popunjeni 1, tris, yamb
    PrimjerL {
        id: "L5",
        popunjeno: &[(SLOBODNA, 0..=0), (SLOBODNA, 9..=9), (SLOBODNA, 13..=13)],
        roll: 1,
        dopusteno: &[1..=31, 32..=32, 59..=59, 61..=68, 70..=72],
    },
    // najava: popunjena skala; upisi kao na početku
    PrimjerL {
        id: "L6",
        popunjeno: &[(NAJAVA, 10..=10)],
        roll: 1,
        dopusteno: &[1..=31, 32..=32, 59..=59, 60..=73],
    },
    // ostalo samo polje 1 u gore, 2. bacanje
    PrimjerL {
        id: "L11",
        popunjeno: &[
            (DOLJE, 0..=13),
            (GORE, 1..=13),
            (SLOBODNA, 0..=13),
            (NAJAVA, 0..=13),
        ],
        roll: 2,
        dopusteno: &[1..=31, 46..=46],
    },
    // ostali dolje yamb i slobodni max, 1. bacanje
    PrimjerL {
        id: "L12",
        popunjeno: &[
            (DOLJE, 0..=12),
            (GORE, 0..=13),
            (SLOBODNA, 0..=5),
            (SLOBODNA, 7..=13),
            (NAJAVA, 0..=13),
        ],
        roll: 1,
        dopusteno: &[1..=31, 45..=45, 66..=66],
    },
];

#[test]
fn primjeri_iz_pravila() {
    for p in PRIMJERI_L {
        let mut board = [[-1; 14]; 4];
        for (col, rows) in p.popunjeno {
            board[*col][rows.clone()].fill(0);
        }
        let s = state_from(1, Config::default(), board, [1, 2, 3, 4, 5], p.roll, None);
        provjeri_masku(
            &s,
            &skup(p.dopusteno),
            &format!("{} (dokumentacija/01-pravila.md §8)", p.id),
        );
    }
}

// ---------------------------------------------------------------------------
// Svojstveni testovi: usporedba s referentnom maskom
// ---------------------------------------------------------------------------

/// Ploča kakva može nastati igrom bez najave: dolje popunjen kao prefiks, gore kao sufiks,
/// slobodna bilo kako, najava prazna
fn ploca() -> impl Strategy<Value = [[i16; 14]; 4]> {
    (
        0..=14usize,
        0..=14usize,
        prop::array::uniform14(any::<bool>()),
    )
        .prop_map(|(dolje, gore, slobodna)| {
            let mut board = [[-1; 14]; 4];
            board[DOLJE][..dolje].fill(0);
            board[GORE][14 - gore..].fill(0);
            for (r, &popunjeno) in slobodna.iter().enumerate() {
                if popunjeno {
                    board[SLOBODNA][r] = 0;
                }
            }
            board
        })
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(10_000))]

    #[test]
    fn maska_jednaka_referentnoj(board in ploca(), roll in 1..=3u8, seed in any::<u64>()) {
        let s = state_from(seed, Config::default(), board, [1, 2, 3, 4, 5], roll, None);
        let ocekivano = referentna_maska(&board, roll);
        if let Some(r) = razlika(&s.legal_mask()[..N], &ocekivano) {
            prop_assert!(false, "roll: {roll}\n{r}\nploča:\n{}", ispis_ploce(&board));
        }
    }
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(1_000))]

    /// Nasumična partija kroz `step` do kraja (dolje, gore i slobodna pune): izbori se koriste u krug
    /// i svaki bira jednu od trenutno dopuštenih akcija. Nakon svakog koraka provjerava se
    /// učinak akcije i da je maska jednaka referentnoj.
    #[test]
    fn nasumicna_igra_maska_nakon_svakog_koraka(
        seed in any::<u64>(),
        izbori in prop::collection::vec(any::<usize>(), 1..300),
    ) {
        let mut s = GameState::new(seed, Config::default());
        // najviše 3 koraka po upisu × 42 upisa = 126; granica štiti od beskonačne petlje
        for korak in 0..200 {
            let m = s.legal_mask();
            let dopusteno: Vec<usize> = (0..N).filter(|&i| m[i]).collect();
            if dopusteno.is_empty() {
                // dolje, gore i slobodna su puni; dalje ide najava (CORE-04)
                break;
            }
            let a = dopusteno[izbori[korak % izbori.len()] % dopusteno.len()];
            let kontekst = format!("korak {korak}: {}", oznaka(a));
            let prije = s.clone();
            let out = s.step(Action(a as u8));
            prop_assert!(out.is_ok(), "{kontekst} vratio {out:?}");
            let out = out.unwrap();

            match Action::decode(a as u8).unwrap() {
                ActionKind::Reroll { .. } => {
                    prop_assert_eq!(s.roll(), prije.roll() + 1, "{}", kontekst);
                    prop_assert_eq!(s.board(), prije.board(), "{}", kontekst);
                    prop_assert_eq!(out.written, None, "{}", kontekst);
                }
                ActionKind::Write { col, row } => {
                    let (c, r) = (col as usize, row as usize);
                    let v = score(row, &prije.dice_view());
                    // upisano je točno ciljno polje, i to bodovima kockica prije upisa
                    let mut ploca = *prije.board();
                    prop_assert_eq!(ploca[c][r], -1, "{}", kontekst);
                    ploca[c][r] = v;
                    prop_assert_eq!(s.board(), &ploca, "{}", kontekst);
                    prop_assert_eq!(s.filled(), prije.filled() + 1, "{}", kontekst);
                    prop_assert_eq!(out.written, Some((col, row, v)), "{}", kontekst);
                    // dense: nagrada je porast ukupnog rezultata (polje + bonus + srednji dio)
                    prop_assert_eq!(out.reward, s.total() - prije.total(), "{}", kontekst);
                    prop_assert_eq!(s.roll(), 1, "{}", kontekst);
                }
                ActionKind::Announce { .. } => unreachable!("indeksi 88–101 nisu u N"),
            }

            let ocekivano = referentna_maska(s.board(), s.roll());
            if let Some(r) = razlika(&s.legal_mask()[..N], &ocekivano) {
                prop_assert!(
                    false,
                    "korak {korak}, nakon {}\nroll: {}\n{r}\nploča:\n{}",
                    oznaka(a),
                    s.roll(),
                    ispis_ploce(s.board())
                );
            }
        }
        prop_assert_eq!(s.filled(), 42, "partija nije došla do kraja\nploča:\n{}", ispis_ploce(s.board()));
    }
}
