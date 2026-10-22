//! Integracijski testovi CORE-06: determinizam i snimke partija.
//! Isti seed i isti seed politike daju istu partiju bit po bit, `replay_frames` iz
//! `seed` + niza akcija rekonstruira svaki korak žive partije, pogrešne snimke vraćaju
//! grešku, a zlatne partije (`tests/data/golden_games.json`) ruše test čim se promijeni
//! način trošenja generatora (tada stare snimke u bazi više ne vrijede).

mod common;

use common::{NAJVISE_KORAKA, opis_partije, oznaka};
use rand::SeedableRng;
use rand_pcg::Pcg64Mcg;
use rayon::prelude::*;
use serde::Deserialize;

use yamb_core::bots::random_action;
use yamb_core::rng::game_seed;
use yamb_core::{
    Action, Config, Error, Frame, GameState, RULES_VERSION, Replay, RewardMode, replay_frames,
};

/// Osnovni seed partija (`game_seed(SEED_PARTIJA, i)`)
const SEED_PARTIJA: u64 = 20261019;
/// Osnovni seed generatora politike (`game_seed(SEED_POLITIKE, i)`)
const SEED_POLITIKE: u64 = 20261020;
/// Broj partija u testu determinizma
const BROJ_PARTIJA: u64 = 10_000;

fn postavke(sort_dice: bool) -> Config {
    Config {
        sort_dice,
        reward_mode: RewardMode::Dense,
    }
}

/// Okvir živog stanja, isti oblik kakav vraća `replay_frames`
fn okvir(s: &GameState, step: u16, action: Option<u8>, reward: i32) -> Frame {
    Frame {
        step,
        action,
        board: *s.board(),
        dice: s.dice_view(),
        roll: s.roll(),
        announced: s.announced(),
        reward,
        total: s.total(),
    }
}

/// Indeks partije, seed politike i `opis_partije` (seed, postavke, niz akcija), za poruke pada
fn opis(i: u64, sort_dice: bool, akcije: &[u8]) -> String {
    format!(
        "partija {i}, seed politike {}\n{}",
        game_seed(SEED_POLITIKE, i),
        opis_partije(game_seed(SEED_PARTIJA, i), postavke(sort_dice), akcije)
    )
}

/// Odigra partiju `i` politikom `random_action` (seed partije `game_seed(20261019, i)`,
/// generator politike `game_seed(20261020, i)`, nagrada `Dense`) i vrati snimku, okvire
/// živog stanja (početni i nakon svake akcije) i konačno stanje.
fn odigraj(i: u64, sort_dice: bool) -> (Replay, Vec<Frame>, GameState) {
    let seed = game_seed(SEED_PARTIJA, i);
    let mut s = GameState::new(seed, postavke(sort_dice));
    let mut politika = Pcg64Mcg::seed_from_u64(game_seed(SEED_POLITIKE, i));
    let mut akcije = Vec::new();
    let mut okviri = vec![okvir(&s, 0, None, 0)];

    while !s.is_over() {
        assert!(
            akcije.len() < NAJVISE_KORAKA,
            "partija predugo traje\n{}",
            opis(i, sort_dice, &akcije)
        );
        let a = random_action(&s.legal_mask(), &mut politika).0;
        akcije.push(a);
        let out = s.step(Action(a)).unwrap_or_else(|e| {
            panic!(
                "dopuštena akcija vratila je {e:?}\n{}",
                opis(i, sort_dice, &akcije)
            )
        });
        okviri.push(okvir(&s, akcije.len() as u16, Some(a), out.reward));
    }

    let snimka = Replay {
        seed,
        sort_dice,
        actions: akcije,
    };
    (snimka, okviri, s)
}

#[test]
fn iste_partije_dvaput() {
    (0..BROJ_PARTIJA).into_par_iter().for_each(|i| {
        let sort_dice = i.is_multiple_of(2);
        let (snimka1, okviri1, kraj1) = odigraj(i, sort_dice);
        let (snimka2, okviri2, kraj2) = odigraj(i, sort_dice);
        let poruka = || opis(i, sort_dice, &snimka1.actions);
        assert_eq!(snimka1, snimka2, "različite akcije\n{}", poruka());
        assert_eq!(
            okviri1,
            okviri2,
            "različiti okviri (nagrade, ploče, kockice)\n{}",
            poruka()
        );
        assert_eq!(kraj1, kraj2, "različito konačno stanje\n{}", poruka());
    });
}

#[test]
fn snimka_jednaka_zivoj_partiji() {
    for i in 0..200_u64 {
        let sort_dice = i.is_multiple_of(2);
        let (snimka, zivi, kraj) = odigraj(i, sort_dice);
        let poruka = || opis(i, sort_dice, &snimka.actions);

        let okviri =
            replay_frames(&snimka).unwrap_or_else(|e| panic!("snimka vratila {e:?}\n{}", poruka()));
        assert_eq!(okviri.len(), snimka.actions.len() + 1, "{}", poruka());
        for (k, (o, z)) in okviri.iter().zip(&zivi).enumerate() {
            assert_eq!(o, z, "okvir {k} se razlikuje od žive partije\n{}", poruka());
        }
        let zadnji = okviri.last().unwrap();
        assert_eq!(&zadnji.board, kraj.board(), "{}", poruka());
        assert_eq!(zadnji.total, kraj.total(), "{}", poruka());
    }
}

#[test]
fn nedopustena_akcija_na_indeksu_10() {
    for i in 0..100_u64 {
        let sort_dice = i.is_multiple_of(2);
        let (mut snimka, _, _) = odigraj(i, sort_dice);

        // stanje prije akcije na indeksu 10
        let mut s = GameState::new(snimka.seed, postavke(sort_dice));
        for &a in &snimka.actions[..10] {
            s.step(Action(a)).unwrap();
        }

        // upis u već popunjeno polje; nakon 10 akcija upisana su barem 2 polja,
        // jer potez ima najviše 4 akcije (2 REROLL-a, najava, upis)
        let (c, r) = (0..4)
            .flat_map(|c| (0..14).map(move |r| (c, r)))
            .find(|&(c, r)| s.board()[c][r] != -1)
            .expect("nakon 10 akcija mora biti popunjeno polje");
        let losa = (32 + 14 * c + r) as u8;
        assert!(
            !s.legal_mask()[losa as usize],
            "upis {} u popunjeno polje je dopušten\n{}",
            oznaka(losa),
            opis(i, sort_dice, &snimka.actions[..10])
        );

        snimka.actions[10] = losa;
        assert_eq!(
            replay_frames(&snimka),
            Err(Error::IllegalAction(losa)),
            "{}",
            opis(i, sort_dice, &snimka.actions[..=10])
        );
    }
}

#[test]
fn akcija_nakon_kraja() {
    for i in 0..100_u64 {
        let sort_dice = i.is_multiple_of(2);
        let (mut snimka, _, _) = odigraj(i, sort_dice);
        snimka.actions.push(32);
        assert_eq!(
            replay_frames(&snimka),
            Err(Error::GameOver),
            "{}",
            opis(i, sort_dice, &snimka.actions)
        );
    }
}

#[test]
fn slozeno_i_neslozeno_isti_multiskup() {
    for i in 0..10_000 {
        let seed = game_seed(SEED_PARTIJA, i);
        let slozeno = GameState::new(seed, postavke(true)).dice_view();
        let mut neslozeno = GameState::new(seed, postavke(false)).dice_view();
        neslozeno.sort();
        assert_eq!(slozeno, neslozeno, "seed {seed}");
    }
}

// ---------------------------------------------------------------------------
// Zlatne partije
// ---------------------------------------------------------------------------

#[derive(Deserialize)]
struct ZlatneDatoteka {
    rules_version: String,
    games: Vec<ZlatnaPartija>,
}

#[derive(Deserialize)]
struct ZlatnaPartija {
    seed: u64,
    sort_dice: bool,
    /// Akcije kao heks niz, dva znaka po akciji
    actions: String,
    expected_board: [[i16; 14]; 4],
    expected_total: i32,
}

fn iz_heksa(heks: &str) -> Vec<u8> {
    assert_eq!(heks.len() % 2, 0, "heks niz neparne duljine");
    (0..heks.len())
        .step_by(2)
        .map(|k| u8::from_str_radix(&heks[k..k + 2], 16).expect("neispravan heks"))
        .collect()
}

#[test]
fn zlatne_partije() {
    let datoteka: ZlatneDatoteka = serde_json::from_str(include_str!("data/golden_games.json"))
        .expect("tests/data/golden_games.json nije ispravan");
    assert_eq!(datoteka.rules_version, RULES_VERSION);
    assert_eq!(datoteka.games.len(), 5);

    for (k, p) in datoteka.games.iter().enumerate() {
        let snimka = Replay {
            seed: p.seed,
            sort_dice: p.sort_dice,
            actions: iz_heksa(&p.actions),
        };
        let okviri = replay_frames(&snimka)
            .unwrap_or_else(|e| panic!("zlatna partija {k} (seed {}) vratila je {e:?}", p.seed));
        let zadnji = okviri.last().unwrap();
        assert_eq!(
            zadnji.board, p.expected_board,
            "zlatna partija {k} (seed {}): druga ploča",
            p.seed
        );
        assert_eq!(
            zadnji.total, p.expected_total,
            "zlatna partija {k} (seed {}): drugi total",
            p.seed
        );
    }
}
