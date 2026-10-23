//! Integracijski testovi CORE-04: najava i prisilna najava.
//! Prolaze sve putove najave kroz `step` (najava pa odmah upis, najava pa jedno ili dva
//! bacanja, uspjela i neuspjela najava), prisilnu najavu do kraja partije i primjere
//! L7–L10 iz `dokumentacija/01-pravila.md` §8. Maska se gleda na svih 102 indeksa.

use std::ops::RangeInclusive;

use yamb_core::testing::{set_dice, state_from};
use yamb_core::{Action, ActionKind, Column, Config, Error, GameState, N_ACTIONS, Row};

const DOLJE: usize = Column::Down as usize;
const GORE: usize = Column::Up as usize;
const SLOBODNA: usize = Column::Free as usize;
const NAJAVA: usize = Column::Announce as usize;

// ---------------------------------------------------------------------------
// Akcije koje se koriste u testovima (kodiranje iz api/core.md)
//   REROLL 1–31: bitovi govore koje se kockice bacaju
//   WRITE  32 + 14 · stupac + redak   (najava je stupac 3 → 74 + redak)
//   ANNOUNCE 88 + redak
// Test `konstante_akcija` provjerava da svaka konstanta znači ono što joj ime kaže.
// ---------------------------------------------------------------------------

/// Sva ponovna bacanja (svaki neprazan podskup kockica)
const SVA_BACANJA: RangeInclusive<u8> = 1..=31;
/// Ponovno bacanje samo prve kockice (bitovi 00001)
const BACI_PRVU: u8 = 1;

/// Sve najave, od jedinica do yamba
const SVE_NAJAVE: RangeInclusive<u8> = 88..=101;
const NAJAVI_JEDINICE: u8 = 88;
const NAJAVI_TRIS: u8 = 97;
const NAJAVI_SKALU: u8 = 98;
const NAJAVI_POKER: u8 = 100;
const NAJAVI_YAMB: u8 = 101;

const UPIS_NAJAVA_TRIS: u8 = 83;
const UPIS_NAJAVA_POKER: u8 = 86;
const UPIS_NAJAVA_YAMB: u8 = 87;

const UPIS_DOLJE_JEDINICE: u8 = 32;
const UPIS_GORE_YAMB: u8 = 59;
/// Svi upisi u slobodni stupac
const SVI_UPISI_SLOBODNA: RangeInclusive<u8> = 60..=73;
const UPIS_SLOBODNA_MAX: u8 = 66;
const UPIS_SLOBODNA_TRIS: u8 = 69;

/// Kockice za stanja u kojima vrijednosti kockica nisu bitne
const BILO_KOJE_KOCKICE: [u8; 5] = [1, 2, 3, 4, 5];

// ---------------------------------------------------------------------------
// Pomoćne funkcije
// ---------------------------------------------------------------------------

/// Maska u kojoj su dopuštene točno zadane akcije,
/// npr. `skup(SVA_BACANJA.chain([UPIS_NAJAVA_TRIS]))`
fn skup(akcije: impl IntoIterator<Item = u8>) -> [bool; N_ACTIONS] {
    let mut m = [false; N_ACTIONS];
    for a in akcije {
        m[a as usize] = true;
    }
    m
}

/// Čitljiv naziv akcije, npr. `97 (ANNOUNCE Trips)` ili `83 (najava Trips)`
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

/// Kockice, roll, najavljeni redak i ploča, za poruke pada
fn opis(s: &GameState) -> String {
    format!(
        "kockice: {:?}\nroll: {}\nnajava: {:?}\nploča:\n{}",
        s.dice_view(),
        s.roll(),
        s.announced(),
        ispis_ploce(s.board())
    )
}

/// Usporedi masku stanja s očekivanom; pri padu ispiše razliku maski i stanje
fn provjeri_masku(s: &GameState, ocekivano: &[bool; N_ACTIONS], kontekst: &str) {
    let m = s.legal_mask();
    let visak: Vec<String> = (0..N_ACTIONS)
        .filter(|&i| m[i] && !ocekivano[i])
        .map(oznaka)
        .collect();
    let manjak: Vec<String> = (0..N_ACTIONS)
        .filter(|&i| !m[i] && ocekivano[i])
        .map(oznaka)
        .collect();
    if !visak.is_empty() || !manjak.is_empty() {
        panic!(
            "{kontekst}: maska se razlikuje\n\
             višak (dopušteno, a ne bi smjelo): {visak:?}\n\
             manjak (nije dopušteno, a trebalo bi): {manjak:?}\n{}",
            opis(s)
        );
    }
}

/// Nedopuštena akcija vraća `IllegalAction` i ne mijenja stanje (uklj. generator)
fn provjeri_nedopusteno(s: &mut GameState, a: u8) {
    let klon = s.clone();
    assert_eq!(
        s.step(Action(a)),
        Err(Error::IllegalAction(a)),
        "{}",
        opis(s)
    );
    assert!(*s == klon, "akcija {a} je promijenila stanje\n{}", opis(s));
}

/// Ploča na kojoj su sva polja popunjena (0) osim zadanih polja najave
fn ploca_prazno_u_najavi(prazno: &[Row]) -> [[i16; 14]; 4] {
    let mut board = [[0; 14]; 4];
    for &r in prazno {
        board[NAJAVA][r as usize] = -1;
    }
    board
}

/// Stanje s pločom `board`, proizvoljnim kockicama, 1. bacanjem i bez najave
fn prvo_bacanje(board: [[i16; 14]; 4]) -> GameState {
    state_from(1, Config::default(), board, BILO_KOJE_KOCKICE, 1, None)
}

// ---------------------------------------------------------------------------
// Testovi
// ---------------------------------------------------------------------------

/// Imena konstanti akcija odgovaraju kodiranju akcija
#[test]
fn konstante_akcija() {
    let najava = |row| Ok(ActionKind::Announce { row });
    let upis = |col, row| Ok(ActionKind::Write { col, row });

    assert_eq!(
        Action::decode(BACI_PRVU),
        Ok(ActionKind::Reroll { mask: 1 })
    );
    assert_eq!(Action::decode(NAJAVI_JEDINICE), najava(Row::Ones));
    assert_eq!(Action::decode(NAJAVI_TRIS), najava(Row::Trips));
    assert_eq!(Action::decode(NAJAVI_SKALU), najava(Row::Straight));
    assert_eq!(Action::decode(NAJAVI_POKER), najava(Row::Poker));
    assert_eq!(Action::decode(NAJAVI_YAMB), najava(Row::Yamb));
    assert_eq!(
        Action::decode(UPIS_NAJAVA_TRIS),
        upis(Column::Announce, Row::Trips)
    );
    assert_eq!(
        Action::decode(UPIS_NAJAVA_POKER),
        upis(Column::Announce, Row::Poker)
    );
    assert_eq!(
        Action::decode(UPIS_NAJAVA_YAMB),
        upis(Column::Announce, Row::Yamb)
    );
    assert_eq!(
        Action::decode(UPIS_DOLJE_JEDINICE),
        upis(Column::Down, Row::Ones)
    );
    assert_eq!(Action::decode(UPIS_GORE_YAMB), upis(Column::Up, Row::Yamb));
    assert_eq!(
        Action::decode(UPIS_SLOBODNA_MAX),
        upis(Column::Free, Row::Max)
    );
    assert_eq!(
        Action::decode(UPIS_SLOBODNA_TRIS),
        upis(Column::Free, Row::Trips)
    );
    assert_eq!(
        Action::decode(*SVI_UPISI_SLOBODNA.start()),
        upis(Column::Free, Row::Ones)
    );
    assert_eq!(
        Action::decode(*SVI_UPISI_SLOBODNA.end()),
        upis(Column::Free, Row::Yamb)
    );
}

/// Na početku partije dopuštena su sva bacanja, 16 upisa i svih 14 najava
#[test]
fn pocetak_61_dopustena() {
    let s = GameState::new(1, Config::default());
    let m = s.legal_mask();

    // 31 bacanje + 16 upisa (dolje jedinice, gore yamb, 14 slobodnih) + 14 najava = 61
    assert_eq!(m.iter().filter(|&&b| b).count(), 61, "{}", opis(&s));
    provjeri_masku(
        &s,
        &skup(
            SVA_BACANJA
                .chain([UPIS_DOLJE_JEDINICE, UPIS_GORE_YAMB])
                .chain(SVI_UPISI_SLOBODNA)
                .chain(SVE_NAJAVE),
        ),
        "početak partije",
    );
}

/// Najava ne mijenja kockice ni bacanje; nakon nje smije se bacati ili upisati najavljeno polje
#[test]
fn najava_trisa_maska() {
    let mut s = GameState::new(1, Config::default());
    let kockice = s.dice_view();

    s.step(Action(NAJAVI_TRIS)).unwrap();

    assert_eq!(s.announced(), Some(Row::Trips), "{}", opis(&s));
    assert_eq!(s.roll(), 1, "{}", opis(&s));
    assert_eq!(s.dice_view(), kockice, "{}", opis(&s));
    provjeri_masku(
        &s,
        &skup(SVA_BACANJA.chain([UPIS_NAJAVA_TRIS])),
        "nakon najave trisa",
    );
}

/// Nakon najave smije se bacati do 3. bacanja; tada ostaje samo upis najavljenog polja
#[test]
fn najava_pa_dva_bacanja() {
    let mut s = GameState::new(1, Config::default());
    s.step(Action(NAJAVI_TRIS)).unwrap();

    s.step(Action(BACI_PRVU)).unwrap();
    provjeri_masku(
        &s,
        &skup(SVA_BACANJA.chain([UPIS_NAJAVA_TRIS])),
        "najava trisa, 2. bacanje",
    );

    s.step(Action(BACI_PRVU)).unwrap();
    assert_eq!(s.roll(), 3, "{}", opis(&s));
    assert_eq!(s.announced(), Some(Row::Trips), "{}", opis(&s));
    provjeri_masku(&s, &skup([UPIS_NAJAVA_TRIS]), "najava trisa, 3. bacanje");
}

/// P18: nakon najave smije se stati ranije i upisati odmah, već nakon 1. bacanja
#[test]
fn najava_i_odmah_upis() {
    let mut s = GameState::new(1, Config::default());
    set_dice(&mut s, [5, 5, 5, 1, 2]);
    s.step(Action(NAJAVI_TRIS)).unwrap();

    let out = s.step(Action(UPIS_NAJAVA_TRIS)).unwrap();

    // 3 × 5 + 20 = 35; nakon upisa počinje novi potez bez najave
    assert_eq!(
        out.written,
        Some((Column::Announce, Row::Trips, 35)),
        "{}",
        opis(&s)
    );
    assert_eq!(s.board()[NAJAVA][Row::Trips as usize], 35, "{}", opis(&s));
    assert_eq!(s.announced(), None, "{}", opis(&s));
    assert_eq!(s.roll(), 1, "{}", opis(&s));
    assert_eq!(s.filled(), 1, "{}", opis(&s));
}

/// Najava pokera s pokerom na kockicama upisuje pune bodove
#[test]
fn uspjela_najava_pokera() {
    let mut s = GameState::new(1, Config::default());
    s.step(Action(NAJAVI_POKER)).unwrap();
    set_dice(&mut s, [4, 4, 4, 4, 1]);

    let out = s.step(Action(UPIS_NAJAVA_POKER)).unwrap();

    // 4 × 4 + 50 = 66
    assert_eq!(
        out.written,
        Some((Column::Announce, Row::Poker, 66)),
        "{}",
        opis(&s)
    );
    assert_eq!(s.board()[NAJAVA][Row::Poker as usize], 66, "{}", opis(&s));
}

/// P19: najava yamba bez yamba na kockicama upisuje 0, a polje je ipak popunjeno
#[test]
fn neuspjela_najava_yamba_upisuje_0() {
    let mut s = GameState::new(1, Config::default());
    s.step(Action(NAJAVI_YAMB)).unwrap();
    set_dice(&mut s, [2, 2, 2, 5, 6]);

    let out = s.step(Action(UPIS_NAJAVA_YAMB)).unwrap();

    assert_eq!(
        out.written,
        Some((Column::Announce, Row::Yamb, 0)),
        "{}",
        opis(&s)
    );
    assert_eq!(s.board()[NAJAVA][Row::Yamb as usize], 0, "{}", opis(&s));
    assert_eq!(s.filled(), 1, "{}", opis(&s));
    // popunjeni yamb više se ne može najaviti
    assert!(!s.legal_mask()[NAJAVI_YAMB as usize], "{}", opis(&s));
}

/// P16: najaviti se smije samo nakon 1. bacanja
#[test]
fn najava_nakon_bacanja_zabranjena() {
    let mut s = GameState::new(1, Config::default());
    s.step(Action(BACI_PRVU)).unwrap();

    let m = s.legal_mask();
    for a in SVE_NAJAVE {
        assert!(
            !m[a as usize],
            "{} dopušteno\n{}",
            oznaka(a as usize),
            opis(&s)
        );
    }
    provjeri_nedopusteno(&mut s, NAJAVI_JEDINICE);
}

/// P20: u potezu se najavljuje najviše jedno polje; P18: upisati se smije samo najavljeno
#[test]
fn druga_najava_i_drugi_upis_zabranjeni() {
    let mut s = GameState::new(1, Config::default());
    s.step(Action(NAJAVI_TRIS)).unwrap();

    provjeri_nedopusteno(&mut s, NAJAVI_SKALU);
    provjeri_nedopusteno(&mut s, UPIS_SLOBODNA_TRIS);
}

/// P17: najaviti se smije samo prazno polje najave
#[test]
fn popunjena_najava_ne_moze_se_najaviti() {
    let mut board = [[-1; 14]; 4];
    board[NAJAVA][Row::Trips as usize] = 35;
    let mut s = prvo_bacanje(board);

    // sve kao na početku partije, samo bez najave trisa
    provjeri_masku(
        &s,
        &skup(
            SVA_BACANJA
                .chain([UPIS_DOLJE_JEDINICE, UPIS_GORE_YAMB])
                .chain(SVI_UPISI_SLOBODNA)
                .chain(SVE_NAJAVE.filter(|&a| a != NAJAVI_TRIS)),
        ),
        "popunjen tris u najavi",
    );
    provjeri_nedopusteno(&mut s, NAJAVI_TRIS);
}

/// P21: kad su dolje, gore i slobodna puni, nakon 1. bacanja mora se najaviti
/// (bacanje i upis su zabranjeni dok se ne najavi)
#[test]
fn prisilna_najava_samo_announce() {
    let mut s = prvo_bacanje(ploca_prazno_u_najavi(&[Row::Trips, Row::Yamb]));

    provjeri_masku(&s, &skup([NAJAVI_TRIS, NAJAVI_YAMB]), "prisilna najava");
    provjeri_nedopusteno(&mut s, BACI_PRVU);
    provjeri_nedopusteno(&mut s, UPIS_NAJAVA_TRIS);
}

/// Prisilna najava odigrana do kraja partije: najava yamba (neuspjela),
/// pa u zadnjem potezu najava trisa (uspjela) i partija je gotova
#[test]
fn prisilna_najava_do_kraja_partije() {
    let mut s = prvo_bacanje(ploca_prazno_u_najavi(&[Row::Trips, Row::Yamb]));
    // 3 puna stupca (42) + 12 polja najave
    assert_eq!(s.filled(), 54, "{}", opis(&s));

    // nakon najave opet se smije bacati
    s.step(Action(NAJAVI_YAMB)).unwrap();
    provjeri_masku(
        &s,
        &skup(SVA_BACANJA.chain([UPIS_NAJAVA_YAMB])),
        "nakon prisilne najave yamba",
    );

    set_dice(&mut s, [2, 2, 2, 5, 6]);
    s.step(Action(UPIS_NAJAVA_YAMB)).unwrap();
    assert_eq!(s.board()[NAJAVA][Row::Yamb as usize], 0, "{}", opis(&s));
    assert_eq!(s.filled(), 55, "{}", opis(&s));
    assert!(!s.is_over(), "{}", opis(&s));

    // novi potez: ostao je samo tris, pa je to jedina dopuštena akcija
    assert_eq!(s.roll(), 1, "{}", opis(&s));
    provjeri_masku(&s, &skup([NAJAVI_TRIS]), "novi potez, ostao tris");

    s.step(Action(NAJAVI_TRIS)).unwrap();
    set_dice(&mut s, [5, 5, 5, 1, 2]);
    let out = s.step(Action(UPIS_NAJAVA_TRIS)).unwrap();

    assert_eq!(
        out.written,
        Some((Column::Announce, Row::Trips, 35)),
        "{}",
        opis(&s)
    );
    assert_eq!(s.filled(), 56, "{}", opis(&s));
    assert!(s.is_over(), "{}", opis(&s));
}

/// P22: dok izvan najave ima praznih polja, najava nije obavezna
#[test]
fn nije_prisilna_dok_ima_slobodnog_polja() {
    // najava je cijela prazna, a u slobodnom stupcu je prazan samo max
    let mut board = ploca_prazno_u_najavi(&Row::ALL);
    board[SLOBODNA][Row::Max as usize] = -1;
    let s = prvo_bacanje(board);

    provjeri_masku(
        &s,
        &skup(SVA_BACANJA.chain([UPIS_SLOBODNA_MAX]).chain(SVE_NAJAVE)),
        "prazan slobodni max i cijela najava",
    );
}

// ---------------------------------------------------------------------------
// Primjeri najave iz dokumentacija/01-pravila.md §8 (L7–L10)
// ---------------------------------------------------------------------------

struct PrimjerL {
    id: &'static str,
    /// Popunjena polja: (stupac, raspon redaka); ostala su prazna
    popunjeno: &'static [(usize, RangeInclusive<usize>)],
    roll: u8,
    najava: Option<Row>,
    dopusteno: [bool; N_ACTIONS],
}

fn primjeri_l() -> [PrimjerL; 4] {
    [
        // najavljen poker nakon 1. bacanja → bacanje ili upis pokera u najavu
        PrimjerL {
            id: "L7",
            popunjeno: &[],
            roll: 1,
            najava: Some(Row::Poker),
            dopusteno: skup(SVA_BACANJA.chain([UPIS_NAJAVA_POKER])),
        },
        // najavljen poker, 3. bacanje → samo upis pokera u najavu
        PrimjerL {
            id: "L8",
            popunjeno: &[],
            roll: 3,
            najava: Some(Row::Poker),
            dopusteno: skup([UPIS_NAJAVA_POKER]),
        },
        // ostala samo najava → prisilna najava bilo kojeg polja
        PrimjerL {
            id: "L9",
            popunjeno: &[(DOLJE, 0..=13), (GORE, 0..=13), (SLOBODNA, 0..=13)],
            roll: 1,
            najava: None,
            dopusteno: skup(SVE_NAJAVE),
        },
        // ostali poker i yamb u najavi → prisilna najava jednog od njih
        PrimjerL {
            id: "L10",
            popunjeno: &[
                (DOLJE, 0..=13),
                (GORE, 0..=13),
                (SLOBODNA, 0..=13),
                (NAJAVA, 0..=11),
            ],
            roll: 1,
            najava: None,
            dopusteno: skup([NAJAVI_POKER, NAJAVI_YAMB]),
        },
    ]
}

/// Ploča na kojoj su popunjena (0) zadana polja, a ostala su prazna
fn ploca_s_popunjenim(popunjeno: &[(usize, RangeInclusive<usize>)]) -> [[i16; 14]; 4] {
    let mut board = [[-1; 14]; 4];
    for (col, rows) in popunjeno {
        board[*col][rows.clone()].fill(0);
    }
    board
}

/// Primjeri L7–L10: dopuštene akcije za zadanu ploču, bacanje i najavu
#[test]
fn primjeri_iz_pravila_najava() {
    for p in primjeri_l() {
        let s = state_from(
            1,
            Config::default(),
            ploca_s_popunjenim(p.popunjeno),
            BILO_KOJE_KOCKICE,
            p.roll,
            p.najava,
        );
        provjeri_masku(
            &s,
            &p.dopusteno,
            &format!("{} (dokumentacija/01-pravila.md §8)", p.id),
        );
    }
}

// ---------------------------------------------------------------------------
// Stupac „Dopuštene najave” za primjere L1–L6, L11 i L12 iz dokumentacija/01-pravila.md §8
// (upise za te primjere, indekse 0–87, provjerava `primjeri_iz_pravila` u tests/rules.rs)
// ---------------------------------------------------------------------------

struct PrimjerNajave {
    id: &'static str,
    /// Popunjena polja: (stupac, raspon redaka); ostala su prazna
    popunjeno: &'static [(usize, RangeInclusive<usize>)],
    roll: u8,
    /// Retci koje se smije najaviti
    najave: Vec<Row>,
}

fn primjeri_najave() -> [PrimjerNajave; 8] {
    let sve = Row::ALL.to_vec();
    let nijedna = Vec::new();
    [
        // početak partije → sva polja najave
        PrimjerNajave {
            id: "L1",
            popunjeno: &[],
            roll: 1,
            najave: sve.clone(),
        },
        // dolje: popunjeni 1–4 → sva polja najave
        PrimjerNajave {
            id: "L2",
            popunjeno: &[(DOLJE, 0..=3)],
            roll: 1,
            najave: sve.clone(),
        },
        // gore: popunjeni yamb i poker, 2. bacanje → nema najave (P16)
        PrimjerNajave {
            id: "L3",
            popunjeno: &[(GORE, 12..=13)],
            roll: 2,
            najave: nijedna.clone(),
        },
        // dolje i gore puni, 3. bacanje → nema najave (P16)
        PrimjerNajave {
            id: "L4",
            popunjeno: &[(DOLJE, 0..=13), (GORE, 0..=13)],
            roll: 3,
            najave: nijedna.clone(),
        },
        // slobodna: popunjeni 1, tris, yamb → sva polja najave
        PrimjerNajave {
            id: "L5",
            popunjeno: &[(SLOBODNA, 0..=0), (SLOBODNA, 9..=9), (SLOBODNA, 13..=13)],
            roll: 1,
            najave: sve.clone(),
        },
        // najava: popunjena skala → sva polja najave osim skale (P17)
        PrimjerNajave {
            id: "L6",
            popunjeno: &[(NAJAVA, 10..=10)],
            roll: 1,
            najave: sve
                .iter()
                .copied()
                .filter(|&r| r != Row::Straight)
                .collect(),
        },
        // ostalo samo polje 1 u gore, 2. bacanje → najava je puna
        PrimjerNajave {
            id: "L11",
            popunjeno: &[
                (DOLJE, 0..=13),
                (GORE, 1..=13),
                (SLOBODNA, 0..=13),
                (NAJAVA, 0..=13),
            ],
            roll: 2,
            najave: nijedna.clone(),
        },
        // ostali dolje yamb i slobodni max, 1. bacanje → najava je puna
        PrimjerNajave {
            id: "L12",
            popunjeno: &[
                (DOLJE, 0..=12),
                (GORE, 0..=13),
                (SLOBODNA, 0..=5),
                (SLOBODNA, 7..=13),
                (NAJAVA, 0..=13),
            ],
            roll: 1,
            najave: nijedna,
        },
    ]
}

/// Primjeri L1–L6, L11, L12: dopuštene najave (indeksi 88–101) za zadanu ploču i bacanje
#[test]
fn primjeri_iz_pravila_dopustene_najave() {
    for p in primjeri_najave() {
        let s = state_from(
            1,
            Config::default(),
            ploca_s_popunjenim(p.popunjeno),
            BILO_KOJE_KOCKICE,
            p.roll,
            None,
        );

        // indeksi 0–87 preuzimaju se iz same maske (njih provjerava tests/rules.rs),
        // a na 88–101 očekuju se točno najave iz primjera
        let mut ocekivano = s.legal_mask();
        for row in Row::ALL {
            let a = ActionKind::Announce { row }.encode();
            ocekivano[a as usize] = p.najave.contains(&row);
        }

        provjeri_masku(
            &s,
            &ocekivano,
            &format!(
                "{} (dokumentacija/01-pravila.md §8, dopuštene najave)",
                p.id
            ),
        );
    }
}
