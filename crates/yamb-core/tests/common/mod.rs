//! Zajedničko za integracijske testove: nasumična politika, igranje cijele partije,
//! opis partije i naziv akcije za poruke pada, postavke s nesortiranim kockicama.

// svaka testna datoteka koristi samo dio ovog modula
#![allow(dead_code)]

use rand::{RngExt, SeedableRng};
use rand_pcg::Pcg64Mcg;

use yamb_core::rng::splitmix64;
use yamb_core::{Action, ActionKind, Column, Config, GameState, N_ACTIONS};

/// Osnovni seed iz kojeg se računaju seedovi nasumičnih partija (`game_seed`)
pub const OSNOVNI_SEED: u64 = 20261019;
/// Broj nasumičnih partija po kombinaciji postavki
pub const BROJ_PARTIJA: u64 = 1000;
/// Partija ne može imati više koraka (56 upisa, ≤ 2 REROLL-a i ≤ 1 najava po potezu)
pub const NAJVISE_KORAKA: usize = 56 * 4;

/// Config s nesortiranim kockicama (ostalo zadano)
pub fn nesortirane() -> Config {
    Config {
        sort_dice: false,
        ..Config::default()
    }
}

/// Čitljiv naziv akcije, npr. `64 (slobodna Fives)` ili `17 (REROLL 10001)`
pub fn oznaka(a: u8) -> String {
    match Action::decode(a) {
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

/// Seed, postavke, indeks koraka, niz akcija do pada i zadnja akcija, za poruke pada
pub fn opis_partije(seed: u64, config: Config, akcije: &[u8]) -> String {
    format!(
        "seed {seed}, {config:?}, korak {}\nakcije: {akcije:?}\nzadnja: {}",
        akcije.len(),
        akcije.last().map_or("-".into(), |&a| oznaka(a))
    )
}

/// Jednoliki izbor jedne od dopuštenih akcija
pub fn nasumicna_akcija(s: &GameState, rng: &mut Pcg64Mcg) -> u8 {
    let m = s.legal_mask();
    let dopustene: Vec<u8> = (0..N_ACTIONS as u8).filter(|&a| m[a as usize]).collect();
    assert!(!dopustene.is_empty(), "partija nije gotova, a nema poteza");
    dopustene[rng.random_range(0..dopustene.len())]
}

/// Ishod jedne nasumične partije
pub struct Partija {
    pub stanje: GameState,
    pub akcije: Vec<u8>,
    pub zbroj_nagrada: i32,
    pub upisi: u32,
}

/// Odigra partiju nasumičnom politikom do kraja. Politika ima svoj generator
/// (`splitmix64(seed)`), pa izbor akcija ne ovisi o tome kako jezgra troši generator
/// kockica. `provjera` se poziva na početnom stanju i nakon svakog koraka s nizom
/// akcija do tog trenutka.
///
/// Usput provjerava: nijedna dopuštena akcija ne vraća `Err`, `done` je `true` točno
/// kad partija završi, REROLL i ANNOUNCE ne daju nagradu.
pub fn odigraj_nasumicno(
    seed: u64,
    config: Config,
    mut provjera: impl FnMut(&GameState, &[u8]),
) -> Partija {
    let mut s = GameState::new(seed, config);
    let mut politika = Pcg64Mcg::seed_from_u64(splitmix64(seed));
    let mut akcije = Vec::new();
    let mut zbroj_nagrada = 0;
    let mut upisi = 0;
    provjera(&s, &akcije);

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
                "dopuštena akcija vratila je {e:?}\n{}",
                opis_partije(seed, config, &akcije)
            )
        });
        zbroj_nagrada += out.reward;
        if out.written.is_some() {
            upisi += 1;
        } else {
            assert_eq!(
                out.reward,
                0,
                "REROLL i ANNOUNCE ne daju nagradu\n{}",
                opis_partije(seed, config, &akcije)
            );
        }
        assert_eq!(
            out.done,
            s.is_over(),
            "done mora biti true točno na zadnjem upisu\n{}",
            opis_partije(seed, config, &akcije)
        );
        provjera(&s, &akcije);
    }

    Partija {
        stanje: s,
        akcije,
        zbroj_nagrada,
        upisi,
    }
}
