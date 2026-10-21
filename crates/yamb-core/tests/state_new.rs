//! Integracijski testovi CORE-01: početno stanje, seedovi i dekodiranje akcija.
//! Koriste samo javno sučelje yamb_core, kao Python most i botovi.

use std::collections::HashSet;

use yamb_core::rng::{game_seed, splitmix64};
use yamb_core::{Action, ActionKind, Column, Config, Error, GameState, RewardMode, Row};

/// Config s nesortiranim kockicama (ostalo zadano)
fn nesortirane() -> Config {
    Config {
        sort_dice: false,
        ..Config::default()
    }
}

#[test]
fn pocetno_stanje() {
    let seed = 42;
    let s = GameState::new(seed, Config::default());
    assert_eq!(s.roll(), 1, "seed {seed}");
    assert_eq!(s.filled(), 0, "seed {seed}");
    assert_eq!(s.announced(), None, "seed {seed}");
    assert!(!s.is_over(), "seed {seed}");
    assert_eq!(s.seed(), seed, "seed {seed}");
    assert_eq!(s.board(), &[[-1; 14]; 4], "seed {seed}");

    let kockice = s.dice_view();
    for d in kockice {
        assert!((1..=6).contains(&d), "seed {seed}, kockica {d}");
    }
    assert!(kockice.is_sorted(), "seed {seed}, kockice {kockice:?}");
}

#[test]
fn isti_seed_iste_kockice() {
    let s1 = GameState::new(7, Config::default());
    let s2 = GameState::new(7, Config::default());
    assert_eq!(s1, s2, "seed 7, sortirane");

    let s1 = GameState::new(7, nesortirane());
    let s2 = GameState::new(7, nesortirane());
    assert_eq!(s1, s2, "seed 7, nesortirane");
}

#[test]
fn provjera_sortiranja() {
    for seed in 0..1000 {
        let sortirane = GameState::new(seed, Config::default()).dice_view();
        let mut iz_nesortiranih = GameState::new(seed, nesortirane()).dice_view();
        iz_nesortiranih.sort();
        assert_eq!(iz_nesortiranih, sortirane, "seed {seed}");
    }
}

#[test]
fn prva_bacanja_razlicita() {
    // generator koji ignorira seed dao bi samo jednu petorku
    let petorke: HashSet<[u8; 5]> = (0..1000)
        .map(|seed| GameState::new(seed, nesortirane()).dice_view())
        .collect();
    assert!(
        petorke.len() >= 900,
        "seedovi 0..1000: samo {} različitih petorki",
        petorke.len()
    );
}

#[test]
fn testni_vektori_seedova() {
    // isti vektori kasnije provjeravaju i Python yamb_env.seeding.game_seed
    assert_eq!(splitmix64(0), 0xE220A8397B1DCDAF, "splitmix64(0)");
    assert_eq!(
        game_seed(20261019, 0),
        5956274182541815163,
        "game_seed(20261019, 0)"
    );
    assert_eq!(
        game_seed(20261019, 1),
        12714201419439376771,
        "game_seed(20261019, 1)"
    );
}

#[test]
fn dekodiranje_svih_akcija() {
    for a in 0..=101 {
        let kind = Action::decode(a).unwrap();
        match (a, kind) {
            (0..=31, ActionKind::Reroll { mask }) => assert_eq!(mask, a, "akcija {a}"),
            (32..=87, ActionKind::Write { .. }) => {}
            (88..=101, ActionKind::Announce { .. }) => {}
            _ => panic!("akcija {a}: kriva vrsta {kind:?}"),
        }
        assert_eq!(kind.encode(), a, "akcija {a}");
    }
}

#[test]
fn dekodiranje_primjeri() {
    let primjeri = [
        (
            32,
            ActionKind::Write {
                col: Column::Down,
                row: Row::Ones,
            },
        ),
        (
            59,
            ActionKind::Write {
                col: Column::Up,
                row: Row::Yamb,
            },
        ),
        (
            83,
            ActionKind::Write {
                col: Column::Announce,
                row: Row::Trips,
            },
        ),
        (101, ActionKind::Announce { row: Row::Yamb }),
    ];
    for (a, ocekivano) in primjeri {
        assert_eq!(Action::decode(a), Ok(ocekivano), "akcija {a}");
    }
}

#[test]
fn neispravne_akcije() {
    for a in 102..=255 {
        assert_eq!(
            Action::decode(a),
            Err(Error::InvalidAction(a)),
            "akcija {a}"
        );
    }
}

#[test]
fn zadane_postavke() {
    let cfg = Config::default();
    assert!(cfg.sort_dice);
    assert_eq!(cfg.reward_mode, RewardMode::Dense);
}
