//! Dugotrajni test CORE-06: mnogo nasumičnih partija (`bots::random_action`) paralelno
//! preko `rayon`-a, s provjerom invarijanti stanja nakon svakog koraka. U CI-ju 100 000
//! partija, puna verzija 10 000 000 (`#[ignore]`):
//! `cargo test --release -p yamb-core --test soak -- --ignored --nocapture`.
//! Poruka pada ispisuje seed partije, seed politike i niz akcija, dovoljno za `Replay`.

mod common;

use std::time::Instant;

use common::{NAJVISE_KORAKA, opis_partije};
use rand::SeedableRng;
use rand_pcg::Pcg64Mcg;
use rayon::prelude::*;

use yamb_core::bots::random_action;
use yamb_core::rng::game_seed;
use yamb_core::testing::MAX_SCORE;
use yamb_core::{Action, ActionKind, Config, GameState, N_CELLS, RewardMode};

/// Osnovni seed partija (`game_seed(SEED_PARTIJA, i)`)
const SEED_PARTIJA: u64 = 20261019;
/// Osnovni seed generatora politike (`game_seed(SEED_POLITIKE, i)`)
const SEED_POLITIKE: u64 = 20261020;

/// Postavke partije i: `sort_dice` za parne, `Dense` za i = 0, 1, 4, 5, …, inače `Sparse`
fn postavke(i: u64) -> Config {
    Config {
        sort_dice: i.is_multiple_of(2),
        reward_mode: if (i / 2).is_multiple_of(2) {
            RewardMode::Dense
        } else {
            RewardMode::Sparse
        },
    }
}

/// Broj popunjenih ćelija ploče (≠ −1)
fn popunjeno(s: &GameState) -> u8 {
    s.board().iter().flatten().filter(|&&v| v != -1).count() as u8
}

/// Invarijante koje vrijede u svakom stanju (početnom i nakon svakog koraka)
fn provjeri_stanje(s: &GameState, config: Config, opis: &dyn Fn() -> String) {
    let maska = s.legal_mask();
    if s.is_over() {
        assert!(
            maska.iter().all(|&m| !m),
            "nakon kraja maska nije sva false\n{}",
            opis()
        );
    } else {
        assert!(maska.contains(&true), "nema dopuštenih akcija\n{}", opis());
    }

    let kockice = s.dice_view();
    assert!(
        kockice.iter().all(|d| (1..=6).contains(d)),
        "kockice izvan 1..=6: {kockice:?}\n{}",
        opis()
    );
    if config.sort_dice {
        assert!(
            kockice.is_sorted(),
            "kockice nisu složene: {kockice:?}\n{}",
            opis()
        );
    }

    assert!(
        (1..=3).contains(&s.roll()),
        "roll {} izvan 1..=3\n{}",
        s.roll(),
        opis()
    );
    if s.roll() == 3 {
        assert!(
            !maska[..32].contains(&true),
            "REROLL dopušten pri roll 3\n{}",
            opis()
        );
    }

    for (c, stupac) in s.board().iter().enumerate() {
        for (r, &v) in stupac.iter().enumerate() {
            assert!(
                v == -1 || (0..=MAX_SCORE[r]).contains(&v),
                "ćelija [{c}][{r}] = {v}\n{}",
                opis()
            );
        }
    }
    assert_eq!(
        s.filled(),
        popunjeno(s),
        "filled() ≠ broj ćelija\n{}",
        opis()
    );

    if let Some(r) = s.announced() {
        let upis_najave = 74 + r as usize;
        for (a, &m) in maska.iter().enumerate() {
            assert!(
                !m || a < 32 || a == upis_najave,
                "uz najavu {r:?} dopuštena je akcija {a}\n{}",
                opis()
            );
        }
    }
}

/// Odigra partiju i uz provjeru svih invarijanti; vraća (broj koraka, konačni total)
fn odigraj_i_provjeri(i: u64) -> (u64, i32) {
    let seed = game_seed(SEED_PARTIJA, i);
    let seed_politike = game_seed(SEED_POLITIKE, i);
    let config = postavke(i);
    let mut s = GameState::new(seed, config);
    let mut politika = Pcg64Mcg::seed_from_u64(seed_politike);
    let mut akcije = Vec::new();
    let mut zbroj_nagrada = 0;
    let mut upisi = 0;
    let opis = |akcije: &[u8]| {
        format!(
            "partija {i}, seed politike {seed_politike}\n{}",
            opis_partije(seed, config, akcije)
        )
    };

    provjeri_stanje(&s, config, &|| opis(&akcije));
    while !s.is_over() {
        assert!(
            akcije.len() < NAJVISE_KORAKA,
            "partija predugo traje\n{}",
            opis(&akcije)
        );
        let a = random_action(&s.legal_mask(), &mut politika).0;
        akcije.push(a);
        let filled_prije = s.filled();
        let out = s
            .step(Action(a))
            .unwrap_or_else(|e| panic!("dopuštena akcija vratila je {e:?}\n{}", opis(&akcije)));
        zbroj_nagrada += out.reward;

        let upis = matches!(Action::decode(a), Ok(ActionKind::Write { .. }));
        if upis {
            upisi += 1;
        }
        assert_eq!(
            s.filled(),
            filled_prije + upis as u8,
            "filled() mora rasti za 1 točno pri WRITE\n{}",
            opis(&akcije)
        );
        provjeri_stanje(&s, config, &|| opis(&akcije));
    }

    assert_eq!(upisi, N_CELLS, "broj WRITE koraka\n{}", opis(&akcije));
    let totali: i32 = s.column_totals().iter().map(|ct| ct.total).sum();
    assert_eq!(
        zbroj_nagrada,
        s.total(),
        "Σ nagrada ≠ total()\n{}",
        opis(&akcije)
    );
    assert_eq!(
        totali,
        s.total(),
        "Σ column_totals ≠ total()\n{}",
        opis(&akcije)
    );
    (akcije.len() as u64, s.total())
}

fn soak(n: u64) {
    let pocetak = Instant::now();
    let (koraci, zbroj_totala) = (0..n)
        .into_par_iter()
        .map(|i| {
            let (koraci, total) = odigraj_i_provjeri(i);
            (koraci, total as i64)
        })
        .reduce(|| (0, 0), |a, b| (a.0 + b.0, a.1 + b.1));
    let trajanje = pocetak.elapsed();
    println!(
        "partija: {n}, koraka: {koraci}, trajanje: {:.1} s, prosječni total: {:.2}",
        trajanje.as_secs_f64(),
        zbroj_totala as f64 / n as f64
    );
}

#[test]
fn soak_100k() {
    soak(100_000);
}

#[test]
#[ignore = "puna verzija, pokreće se lokalno u release načinu"]
fn soak_10m() {
    soak(10_000_000);
}
