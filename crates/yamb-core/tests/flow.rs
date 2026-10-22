//! Integracijski testovi CORE-05: tijek partije, nagrada i zbrojevi.
//! Prolaze cijelu partiju od prvog bacanja do kraja, kraj partije (`done`, `GameOver`),
//! početak novog poteza, značenje bitova REROLL u složenom prikazu, primjere nagrade
//! `Dense` i `Sparse` (pravilo iz `api/env.md` §Nagrada) i invarijantu „Σ nagrada = konačni
//! rezultat” na nasumičnim partijama u sve četiri kombinacije postavki.

use rand::{RngExt, SeedableRng};
use rand_pcg::Pcg64Mcg;

use yamb_core::rng::{game_seed, splitmix64};
use yamb_core::testing::{set_dice, state_from};
use yamb_core::{
    Action, ActionKind, Column, Config, Error, GameState, N_ACTIONS, RewardMode, Row, StepOutcome,
};

const DOLJE: usize = Column::Down as usize;
const SLOBODNA: usize = Column::Free as usize;

// ---------------------------------------------------------------------------
// Akcije koje se koriste u testovima (kodiranje iz api/core.md)
//   REROLL 1–31: bit i baca i-tu kockicu prikaza
//   WRITE  32 + 14 · stupac + redak
//   ANNOUNCE 88 + redak
// Test `konstante_akcija` provjerava da svaka konstanta znači ono što joj ime kaže.
// ---------------------------------------------------------------------------

/// Ponovno bacanje svih pet kockica (bitovi 11111)
const BACI_SVE: u8 = 31;
/// Ponovno bacanje prve i pete kockice (bitovi 10001)
const BACI_PRVU_I_PETU: u8 = 17;

const UPIS_DOLJE_JEDINICE: u8 = 32;
const UPIS_DOLJE_SESTICE: u8 = 37;
const UPIS_SLOBODNA_PETICE: u8 = 64;
const UPIS_SLOBODNA_SESTICE: u8 = 65;
const UPIS_SLOBODNA_MAX: u8 = 66;
const UPIS_SLOBODNA_MIN: u8 = 67;
const UPIS_SLOBODNA_YAMB: u8 = 73;

/// Osnovni seed iz kojeg se računaju seedovi nasumičnih partija
const OSNOVNI_SEED: u64 = 20261019;
/// Broj nasumičnih partija po kombinaciji postavki
const BROJ_PARTIJA: u64 = 1000;
/// Partija ne može imati više koraka (56 upisa, ≤ 2 REROLL-a i ≤ 1 najava po potezu)
const NAJVISE_KORAKA: usize = 56 * 4;

/// Stupac iz zadatka CORE-05-TEST: gornji 72 (+30), srednji (28 − 8)·3 = 60,
/// donji 32 + 35 + 50 + 67 + 62 + 75 = 321, ukupno 483
const STUPAC_483: [i16; 14] = [3, 8, 12, 16, 15, 18, 28, 8, 32, 35, 50, 67, 62, 75];

fn sparse() -> Config {
    Config {
        reward_mode: RewardMode::Sparse,
        ..Config::default()
    }
}

fn nesortirane() -> Config {
    Config {
        sort_dice: false,
        ..Config::default()
    }
}

/// Sve četiri kombinacije `sort_dice` × način nagrade
fn sve_postavke() -> [Config; 4] {
    let mut out = [Config::default(); 4];
    let mut i = 0;
    for sort_dice in [true, false] {
        for reward_mode in [RewardMode::Dense, RewardMode::Sparse] {
            out[i] = Config {
                sort_dice,
                reward_mode,
            };
            i += 1;
        }
    }
    out
}

// ---------------------------------------------------------------------------
// Pomoćne funkcije
// ---------------------------------------------------------------------------

/// Čitljiv naziv akcije, npr. `64 (slobodna Fives)` ili `17 (REROLL 10001)`
fn oznaka(a: u8) -> String {
    match Action::decode(a) {
        Ok(ActionKind::Reroll { mask }) => format!("{a} (REROLL {mask:05b})"),
        Ok(ActionKind::Write { col, row }) => {
            let stupac = match col {
                Column::Down => "↓",
                Column::Up => "↑",
                Column::Free => "slobodna",
                Column::Announce => "najava",
            };
            format!("{a} ({stupac} {row:?})")
        }
        Ok(ActionKind::Announce { row }) => format!("{a} (ANNOUNCE {row:?})"),
        Err(_) => format!("{a} (neispravna)"),
    }
}

/// Seed, postavke i niz akcija do pada, za poruke pada
fn opis_partije(seed: u64, config: Config, akcije: &[u8]) -> String {
    format!(
        "seed {seed}, {config:?}, korak {}\nakcije: {akcije:?}",
        akcije.len()
    )
}

/// Ploča na kojoj je svako polje popunjeno sa `STUPAC_483` osim zadanih
fn ploca_483_bez(prazna: &[(usize, Row)]) -> [[i16; 14]; 4] {
    let mut board = [STUPAC_483; 4];
    for &(c, r) in prazna {
        board[c][r as usize] = -1;
    }
    board
}

/// Prva dopuštena akcija iz zadanog raspona akcija, ako postoji
fn prva_dopustena(s: &GameState, akcije: std::ops::RangeInclusive<u8>) -> Option<u8> {
    let m = s.legal_mask();
    akcije.into_iter().find(|&a| m[a as usize])
}

/// Jednoliki izbor jedne od dopuštenih akcija
fn nasumicna_akcija(s: &GameState, rng: &mut Pcg64Mcg) -> u8 {
    let m = s.legal_mask();
    let dopustene: Vec<u8> = (0..N_ACTIONS as u8).filter(|&a| m[a as usize]).collect();
    assert!(!dopustene.is_empty(), "partija nije gotova, a nema poteza");
    dopustene[rng.random_range(0..dopustene.len())]
}

/// Ishod jedne nasumične partije
struct Partija {
    stanje: GameState,
    akcije: Vec<u8>,
    zbroj_nagrada: i32,
    upisi: u32,
}

/// Odigra partiju nasumičnom politikom do kraja; politika ima svoj generator, pa ista
/// partija ne ovisi o tome kako jezgra troši svoj generator kockica
fn odigraj_nasumicno(seed: u64, config: Config) -> Partija {
    let mut s = GameState::new(seed, config);
    let mut politika = Pcg64Mcg::seed_from_u64(splitmix64(seed));
    let mut akcije = Vec::new();
    let mut zbroj_nagrada = 0;
    let mut upisi = 0;

    while !s.is_over() {
        assert!(
            akcije.len() < NAJVISE_KORAKA,
            "partija predugo traje\n{}",
            opis_partije(seed, config, &akcije)
        );
        let a = nasumicna_akcija(&s, &mut politika);
        akcije.push(a);
        let out = s.step(Action(a)).unwrap_or_else(|e| {
            panic!(
                "dopuštena akcija {} vratila je {e:?}\n{}",
                oznaka(a),
                opis_partije(seed, config, &akcije)
            )
        });
        zbroj_nagrada += out.reward;
        if out.written.is_some() {
            upisi += 1;
        }
        assert_eq!(
            out.done,
            s.is_over(),
            "done mora biti true točno na zadnjem upisu\n{}",
            opis_partije(seed, config, &akcije)
        );
        if out.written.is_none() {
            assert_eq!(
                out.reward,
                0,
                "REROLL i ANNOUNCE ne daju nagradu\n{}",
                opis_partije(seed, config, &akcije)
            );
        }
    }

    Partija {
        stanje: s,
        akcije,
        zbroj_nagrada,
        upisi,
    }
}

// ---------------------------------------------------------------------------
// Testovi: konstante i tijek partije
// ---------------------------------------------------------------------------

/// Imena konstanti akcija odgovaraju kodiranju akcija
#[test]
fn konstante_akcija() {
    let upis = |col, row| Ok(ActionKind::Write { col, row });

    assert_eq!(
        Action::decode(BACI_SVE),
        Ok(ActionKind::Reroll { mask: 0b11111 })
    );
    assert_eq!(
        Action::decode(BACI_PRVU_I_PETU),
        Ok(ActionKind::Reroll { mask: 0b10001 })
    );
    assert_eq!(
        Action::decode(UPIS_DOLJE_JEDINICE),
        upis(Column::Down, Row::Ones)
    );
    assert_eq!(
        Action::decode(UPIS_DOLJE_SESTICE),
        upis(Column::Down, Row::Sixes)
    );
    assert_eq!(
        Action::decode(UPIS_SLOBODNA_PETICE),
        upis(Column::Free, Row::Fives)
    );
    assert_eq!(
        Action::decode(UPIS_SLOBODNA_SESTICE),
        upis(Column::Free, Row::Sixes)
    );
    assert_eq!(
        Action::decode(UPIS_SLOBODNA_MAX),
        upis(Column::Free, Row::Max)
    );
    assert_eq!(
        Action::decode(UPIS_SLOBODNA_MIN),
        upis(Column::Free, Row::Min)
    );
    assert_eq!(
        Action::decode(UPIS_SLOBODNA_YAMB),
        upis(Column::Free, Row::Yamb)
    );
}

/// Partija bez ponovnih bacanja: u svakom potezu prvi dopušteni upis. Kad ostane samo
/// stupac najave (P21 prisilna najava), potez je najava prvog praznog retka pa njegov
/// upis. Partija završava točno na 56. upisu.
#[test]
fn partija_samo_upisima_zavrsava_na_56() {
    let mut s = GameState::new(game_seed(OSNOVNI_SEED, 0), Config::default());
    let mut akcije = Vec::new();

    for n in 1..=56 {
        let a = match prva_dopustena(&s, 32..=87) {
            Some(a) => a,
            None => {
                let najava = prva_dopustena(&s, 88..=101).expect("prisilna najava");
                akcije.push(najava);
                s.step(Action(najava)).unwrap();
                prva_dopustena(&s, 32..=87).expect("upis najavljenog retka")
            }
        };
        akcije.push(a);
        let out = s.step(Action(a)).unwrap();

        assert!(out.written.is_some(), "upis {n}, akcija {}", oznaka(a));
        assert_eq!(out.done, n == 56, "upis {n}, akcije {akcije:?}");
        assert_eq!(s.filled(), n as u8);
    }

    assert!(s.is_over());
    assert_eq!(s.filled(), 56);
    assert_eq!(s.legal_mask(), [false; N_ACTIONS]);
    let prije = s.clone();
    assert_eq!(s.step(Action(UPIS_DOLJE_JEDINICE)), Err(Error::GameOver));
    assert_eq!(s, prije, "GameOver ne mijenja stanje");
}

/// Nakon upisa počinje novi potez: 1. bacanje, bez najave, svih 5 kockica bačeno iznova
#[test]
fn upis_pocinje_novi_potez() {
    let seed = 42;
    let mut s = GameState::new(seed, Config::default());
    s.step(Action(BACI_PRVU_I_PETU)).unwrap();
    assert_eq!(s.roll(), 2);

    let out = s.step(Action(UPIS_SLOBODNA_PETICE)).unwrap();

    assert!(!out.done);
    assert_eq!(s.roll(), 1);
    assert_eq!(s.announced(), None);
    assert_eq!(s.filled(), 1);

    // Novo bacanje troši pet brojeva iz generatora, kao i REROLL svih pet kockica:
    // partija istog seeda koja dvaput baca 1. i 5. kockicu pa sve ima iste kockice.
    let mut usporedna = GameState::new(seed, Config::default());
    usporedna.step(Action(BACI_PRVU_I_PETU)).unwrap();
    usporedna.step(Action(BACI_SVE)).unwrap();
    assert_eq!(s.dice_view(), usporedna.dice_view());

    // Stanje s istom pločom, kockicama i bacanjem, ali generatorom tek nakon prvog
    // bacanja, razlikuje se od `s` samo u generatoru, a on je napredovao.
    let bez_upisa = state_from(seed, Config::default(), *s.board(), s.dice_view(), 1, None);
    assert_eq!(bez_upisa.board(), s.board());
    assert_eq!(bez_upisa.dice_view(), s.dice_view());
    assert_eq!(bez_upisa.filled(), s.filled());
    assert_ne!(bez_upisa, s, "generator nije napredovao");
}

/// Nakon dva ponovna bacanja (3. bacanje) nijedan REROLL nije dopušten
#[test]
fn dva_bacanja_pa_nema_rerolla() {
    let mut s = GameState::new(42, Config::default());
    s.step(Action(BACI_SVE)).unwrap();
    s.step(Action(BACI_SVE)).unwrap();

    assert_eq!(s.roll(), 3);
    assert!(s.legal_mask()[..32].iter().all(|&m| !m));
    assert_eq!(
        s.step(Action(BACI_SVE)),
        Err(Error::IllegalAction(BACI_SVE))
    );
}

/// D23 pale su `[5,2,6,2,1]`, prikaz `[1,2,2,5,6]`; bitovi 0 i 4 bacaju 1 i 6 iz prikaza
#[test]
fn reroll_slozeni_prikaz() {
    let mut s = GameState::new(42, Config::default());
    set_dice(&mut s, [5, 2, 6, 2, 1]);
    assert_eq!(s.dice_view(), [1, 2, 2, 5, 6]);

    s.step(Action(BACI_PRVU_I_PETU)).unwrap();

    assert_eq!(s.roll(), 2);
    let d = s.dice_view();
    let mut slozeno = d;
    slozeno.sort();
    assert_eq!(d, slozeno, "kockice ostaju složene");
    let mut ostale = d.to_vec();
    for v in [2, 2, 5] {
        let i = ostale
            .iter()
            .position(|&x| x == v)
            .unwrap_or_else(|| panic!("zadržana {v} nedostaje u {d:?}"));
        ostale.remove(i);
    }
}

/// Bez slaganja bit i je kockica na poziciji i kako je pala
#[test]
fn reroll_neslozeni_prikaz() {
    let mut s = GameState::new(42, nesortirane());
    set_dice(&mut s, [5, 2, 6, 2, 1]);

    s.step(Action(BACI_PRVU_I_PETU)).unwrap();

    assert_eq!(s.roll(), 2);
    assert_eq!(s.dice_view()[1..4], [2, 6, 2]);
}

// ---------------------------------------------------------------------------
// Testovi: nagrada
// ---------------------------------------------------------------------------

/// Jedan upis s očekivanom nagradom u načinu `Dense`
struct PrimjerNagrade {
    opis: &'static str,
    board: [[i16; 14]; 4],
    kockice: [u8; 5],
    akcija: u8,
    upisano: (Column, Row, i16),
    dense: i32,
}

fn primjeri_nagrade() -> [PrimjerNagrade; 4] {
    let mut bonus = [[-1; 14]; 4];
    bonus[DOLJE][..5].copy_from_slice(&[3, 8, 12, 16, 15]);

    let mut tocno_60 = [[-1; 14]; 4];
    tocno_60[SLOBODNA][..6].copy_from_slice(&[4, 6, 9, 12, -1, 24]);

    let mut srednji = [[-1; 14]; 4];
    srednji[SLOBODNA][Row::Ones as usize] = 2;
    srednji[SLOBODNA][Row::Max as usize] = 27;

    let mut max_manji = [[-1; 14]; 4];
    max_manji[SLOBODNA][Row::Ones as usize] = 3;
    max_manji[SLOBODNA][Row::Min as usize] = 20;

    [
        PrimjerNagrade {
            opis: "↓ gornji 54, šestice 18 → 18 + bonus 30",
            board: bonus,
            kockice: [6, 6, 6, 2, 1],
            akcija: UPIS_DOLJE_SESTICE,
            upisano: (Column::Down, Row::Sixes, 18),
            dense: 48,
        },
        PrimjerNagrade {
            opis: "slobodni gornji 55, petice 5 → gornji točno 60: 5 + 30",
            board: tocno_60,
            kockice: [5, 1, 2, 3, 4],
            akcija: UPIS_SLOBODNA_PETICE,
            upisano: (Column::Free, Row::Fives, 5),
            dense: 35,
        },
        PrimjerNagrade {
            opis: "slobodni jedinice 2, max 27; min 9 → samo srednji (27 − 9)·2",
            board: srednji,
            kockice: [1, 1, 2, 2, 3],
            akcija: UPIS_SLOBODNA_MIN,
            upisano: (Column::Free, Row::Min, 9),
            dense: 36,
        },
        PrimjerNagrade {
            opis: "slobodni jedinice 3, min 20; max 15 → 0 (max sam ne boduje, max < min)",
            board: max_manji,
            kockice: [1, 2, 3, 4, 5],
            akcija: UPIS_SLOBODNA_MAX,
            upisano: (Column::Free, Row::Max, 15),
            dense: 0,
        },
    ]
}

/// Primjeri nagrade `Dense` iz zadatka CORE-05-TEST; isti upisi u `Sparse` daju 0
#[test]
fn primjeri_nagrade_dense_i_sparse() {
    for p in primjeri_nagrade() {
        for (config, ocekivano) in [(Config::default(), p.dense), (sparse(), 0)] {
            let mut s = state_from(1, config, p.board, p.kockice, 1, None);

            let out = s.step(Action(p.akcija)).unwrap();

            assert_eq!(
                out,
                StepOutcome {
                    reward: ocekivano,
                    done: false,
                    written: Some(p.upisano),
                },
                "{} ({:?})",
                p.opis,
                config.reward_mode
            );
        }
    }
}

/// Bonus se isplaćuje točno jednom: drugi upis u gornji dio nakon ≥ 60 ne daje +30
#[test]
fn bonus_se_isplacuje_jednom() {
    let mut board = [[-1; 14]; 4];
    board[SLOBODNA][..4].copy_from_slice(&[5, 10, 15, 20]);
    let mut s = state_from(1, Config::default(), board, [5; 5], 1, None);

    // petice 25 → gornji 75: 25 + 30
    assert_eq!(s.step(Action(UPIS_SLOBODNA_PETICE)).unwrap().reward, 55);

    // šestice s kockicama bez šestica → 0 bodova, a bonus se ne plaća drugi put
    set_dice(&mut s, [1, 1, 1, 1, 1]);
    let out = s.step(Action(UPIS_SLOBODNA_SESTICE)).unwrap();
    assert_eq!(out.reward, 0);
    assert_eq!(out.written, Some((Column::Free, Row::Sixes, 0)));
    assert_eq!(s.column_totals()[SLOBODNA].bonus, 30);
}

/// Zadnji (56.) upis završava partiju; `Sparse` tada vraća cijeli rezultat,
/// `Dense` samo bodove tog polja
#[test]
fn zadnji_upis_sparse_daje_total() {
    let board = ploca_483_bez(&[(SLOBODNA, Row::Yamb)]);
    for config in [sparse(), Config::default()] {
        let mut s = state_from(1, config, board, [6; 5], 1, None);
        assert_eq!(s.filled(), 55);

        let out = s.step(Action(UPIS_SLOBODNA_YAMB)).unwrap();

        let (_, _, bodovi) = out.written.expect("upis");
        assert!(out.done);
        assert!(s.is_over());
        assert_eq!(s.total(), 4 * 483 - 75 + bodovi as i32);
        let ocekivano = match config.reward_mode {
            RewardMode::Sparse => s.total(),
            RewardMode::Dense => bodovi as i32,
        };
        assert_eq!(out.reward, ocekivano, "{:?}", config.reward_mode);
    }
}

/// Ploča s četiri ista stupca `STUPAC_483`: 483 po stupcu, 1932 ukupno
#[test]
fn zbrojevi_ploce() {
    let s = state_from(1, Config::default(), [STUPAC_483; 4], [1; 5], 1, None);

    for (c, ct) in s.column_totals().iter().enumerate() {
        assert_eq!(ct.upper, 72, "stupac {c}");
        assert_eq!(ct.bonus, 30, "stupac {c}");
        assert_eq!(ct.middle, 60, "stupac {c}");
        assert_eq!(ct.lower, 321, "stupac {c}");
        assert_eq!(ct.total, 483, "stupac {c}");
    }
    assert_eq!(s.total(), 1932);
}

// ---------------------------------------------------------------------------
// Svojstveni testovi: nasumične partije
// ---------------------------------------------------------------------------

/// U svakoj nasumičnoj partiji, za sve četiri kombinacije postavki: 56 upisa, nijedan
/// `Err` za dopuštenu akciju, `done` samo na zadnjem upisu i
/// Σ nagrada == `total()` == Σ zbrojeva stupaca.
#[test]
fn nasumicne_partije_zbroj_nagrada_jednak_totalu() {
    for config in sve_postavke() {
        for i in 0..BROJ_PARTIJA {
            let seed = game_seed(OSNOVNI_SEED, i);
            let mut p = odigraj_nasumicno(seed, config);
            let opis = opis_partije(seed, config, &p.akcije);

            assert_eq!(p.upisi, 56, "{opis}");
            assert_eq!(p.zbroj_nagrada, p.stanje.total(), "{opis}");
            let zbroj_stupaca: i32 = p.stanje.column_totals().iter().map(|ct| ct.total).sum();
            assert_eq!(p.stanje.total(), zbroj_stupaca, "{opis}");
            assert_eq!(
                p.stanje.step(Action(BACI_SVE)),
                Err(Error::GameOver),
                "{opis}"
            );
        }
    }
}

/// Način nagrade ne mijenja tijek partije: isti seed i ista politika daju iste
/// akcije i istu ploču u `Dense` i `Sparse`
#[test]
fn nacin_nagrade_ne_mijenja_tijek() {
    for sort_dice in [true, false] {
        let dense = Config {
            sort_dice,
            ..Config::default()
        };
        let sparse = Config {
            sort_dice,
            ..sparse()
        };
        for i in 0..100 {
            let seed = game_seed(OSNOVNI_SEED, i);
            let a = odigraj_nasumicno(seed, dense);
            let b = odigraj_nasumicno(seed, sparse);

            assert_eq!(a.akcije, b.akcije, "seed {seed}, sort_dice {sort_dice}");
            assert_eq!(
                a.stanje.board(),
                b.stanje.board(),
                "seed {seed}, sort_dice {sort_dice}"
            );
        }
    }
}
