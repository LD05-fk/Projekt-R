//! Integracijski testovi MP-01: partija 2–4 igrača i njezina snimka.
//! Uzor su neovisne partije jednog igrača („zrcala”): svako sjedalo mora u svakom trenutku
//! izgledati točno kao `GameState` s njegovim seedom i njegovim akcijama. Time je dokazano i
//! da tuđe odluke ne mijenjaju kockice.

use proptest::prelude::*;
use rand::SeedableRng;
use rand_pcg::Pcg64Mcg;

use yamb_core::bots::{greedy_action, random_action};
use yamb_core::rng::game_seed;
use yamb_core::{
    Action, Config, Error, FLAT_OBS_DIM, GameState, MULTI_FLAT_OBS_DIM, MultiGame, MultiObsDictMut,
    ObsDictMut, RewardMode, replay_match_frames,
};

const NAJVECI_REZULTAT: f32 = 2448.0;

/// Opažanje jednog igrača: ploča, kockice, bacanje, najava i potez.
type Solo = ([i16; 56], [u8; 5], i8, i8, i16);

fn postavke(sort_dice: bool) -> Config {
    Config {
        sort_dice,
        reward_mode: RewardMode::Dense,
    }
}

fn seedovi(n: u8, seed: u64) -> Vec<u64> {
    let mut seeds = Vec::new();
    for i in 0..n {
        seeds.push(game_seed(seed, i as u64));
    }
    seeds
}

fn solo_opazanje(s: &GameState) -> Solo {
    let mut o: Solo = ([0; 56], [0; 5], 0, 0, 0);
    s.write_obs_dict(ObsDictMut {
        board: &mut o.0,
        dice: &mut o.1,
        roll: &mut o.2,
        announced: &mut o.3,
        turn: &mut o.4,
    });
    o
}

/// Oba oblika opažanja svakog sjedala moraju odgovarati zrcalima.
fn provjeri_opazanja(game: &MultiGame, zrcala: &[GameState]) {
    let n = zrcala.len();
    let mut ocekivani_totals = [-1i16; 4];
    let mut ocekivani_filled = [-1i16; 4];
    for (i, z) in zrcala.iter().enumerate() {
        ocekivani_totals[i] = z.total() as i16;
        ocekivani_filled[i] = z.filled() as i16;
    }

    for (sjedalo, zrcalo) in zrcala.iter().enumerate() {
        let mut o: Solo = ([0; 56], [0; 5], 0, 0, 0);
        let (mut totals, mut filled) = ([9; 4], [9; 4]);
        let (mut seat, mut num_players) = (9, 9);
        game.write_obs_dict(
            sjedalo as u8,
            MultiObsDictMut {
                board: &mut o.0,
                dice: &mut o.1,
                roll: &mut o.2,
                announced: &mut o.3,
                turn: &mut o.4,
                totals: &mut totals,
                filled: &mut filled,
                seat: &mut seat,
                num_players: &mut num_players,
            },
        );
        assert_eq!(o, solo_opazanje(zrcalo), "sjedalo {sjedalo}");
        assert_eq!(totals, ocekivani_totals);
        assert_eq!(filled, ocekivani_filled);
        assert_eq!((seat, num_players), (sjedalo as i8, n as i8));

        let mut ocekivano = vec![0.0; FLAT_OBS_DIM];
        zrcalo.write_obs_flat(&mut ocekivano);
        ocekivano.push(zrcalo.total() as f32 / NAJVECI_REZULTAT);
        for k in 1..n {
            let protivnik = &zrcala[(sjedalo + k) % n];
            ocekivano.push(1.0);
            ocekivano.push(protivnik.total() as f32 / NAJVECI_REZULTAT);
            ocekivano.push(protivnik.filled() as f32 / 56.0);
        }
        ocekivano.resize(MULTI_FLAT_OBS_DIM, 0.0);

        // Stare vrijednosti u bufferu ne smiju ostati.
        let mut flat = vec![9.0; MULTI_FLAT_OBS_DIM];
        game.write_obs_flat(sjedalo as u8, &mut flat);
        assert_eq!(flat, ocekivano, "sjedalo {sjedalo}");
        for v in flat {
            assert!((0.0..=1.0).contains(&v));
        }
    }
}

/// Nasumična partija do kraja; vraća partiju i njezine akcije.
fn odigraj(seeds: &[u64], sort_dice: bool, seed_politike: u64) -> (MultiGame, Vec<u8>) {
    let mut game = MultiGame::new(seeds.len() as u8, seeds, postavke(sort_dice)).unwrap();
    let mut politika = Pcg64Mcg::seed_from_u64(seed_politike);
    let mut akcije = Vec::new();
    while !game.is_over() {
        let a = random_action(&game.legal_mask(), &mut politika);
        game.step(a).unwrap();
        akcije.push(a.0);
    }
    (game, akcije)
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(2000))]

    #[test]
    fn partija_je_jednaka_neovisnim_partijama(
        n in 2u8..=4, seed: u64, sort_dice: bool, seed_politike: u64,
    ) {
        let config = postavke(sort_dice);
        let seeds = seedovi(n, seed);
        let mut game = MultiGame::new(n, &seeds, config).unwrap();
        let mut zrcala = Vec::new();
        for &s in &seeds {
            zrcala.push(GameState::new(s, config));
        }
        let mut politika = Pcg64Mcg::seed_from_u64(seed_politike);
        let mut akcije = Vec::new();
        let mut upisa = 0;
        let ukupno_upisa = 56 * n as usize;

        while upisa < ukupno_upisa {
            let sjedalo = upisa % n as usize;
            prop_assert_eq!(game.current_seat() as usize, sjedalo, "akcije: {:?}", akcije);
            prop_assert!(!game.is_over());
            prop_assert_eq!(game.ranks(), None);
            prop_assert_eq!(game.legal_mask(), zrcala[sjedalo].legal_mask());
            // Opažanja svih sjedala nakon svake akcije bila bi spora.
            if akcije.len() % 50 == 0 {
                provjeri_opazanja(&game, &zrcala);
            }

            let a = random_action(&game.legal_mask(), &mut politika);
            akcije.push(a.0);
            let ishod = game.step(a);
            let ocekivano = zrcala[sjedalo].step(a).unwrap();
            prop_assert!(ishod.is_ok(), "{:?}, akcije: {:?}", ishod, akcije);
            let ishod = ishod.unwrap();
            if ocekivano.written.is_some() {
                upisa += 1;
            }
            prop_assert_eq!(ishod.seat as usize, sjedalo);
            prop_assert_eq!(ishod.reward, ocekivano.reward);
            prop_assert_eq!(ishod.written, ocekivano.written);
            prop_assert_eq!(ishod.done, upisa == ukupno_upisa);
        }

        prop_assert!(game.is_over());
        provjeri_opazanja(&game, &zrcala);
        for (i, z) in zrcala.iter().enumerate() {
            prop_assert_eq!(game.board(i as u8), z.board());
            prop_assert_eq!(game.totals()[i], z.total());
        }
    }
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(200))]

    #[test]
    fn snimka_je_jednaka_zivoj_partiji(
        n in 2u8..=4, seed: u64, sort_dice: bool, seed_politike: u64,
    ) {
        let seeds = seedovi(n, seed);
        let (_, akcije) = odigraj(&seeds, sort_dice, seed_politike);
        let okviri = replay_match_frames(&seeds, sort_dice, &akcije).unwrap();
        prop_assert_eq!(okviri.len(), akcije.len() + 1);

        let mut ziva = MultiGame::new(n, &seeds, postavke(sort_dice)).unwrap();
        let mut zbroj_nagrada = [0; 4];
        for (i, okvir) in okviri.iter().enumerate() {
            let mut sjedalo = 0;
            let mut akcija = None;
            let mut nagrada = 0;
            if i > 0 {
                let ishod = ziva.step(Action(akcije[i - 1])).unwrap();
                sjedalo = ishod.seat;
                akcija = Some(akcije[i - 1]);
                nagrada = ishod.reward;
            }
            prop_assert_eq!(okvir.step as usize, i);
            prop_assert_eq!(okvir.seat, sjedalo);
            prop_assert_eq!(okvir.action, akcija);
            prop_assert_eq!(okvir.reward, nagrada);
            prop_assert_eq!(okvir.totals, ziva.totals());
            zbroj_nagrada[sjedalo as usize] += nagrada;
            for s in 0..n {
                prop_assert_eq!(&okvir.boards[s as usize], ziva.board(s));
            }
            for s in n as usize..4 {
                prop_assert_eq!(okvir.boards[s], [[-1; 14]; 4]);
            }
        }
        for (s, zbroj) in zbroj_nagrada.iter().enumerate().take(n as usize) {
            prop_assert_eq!(*zbroj, ziva.totals()[s]);
        }
    }
}

#[test]
fn okvir_ima_kockice_bacanje_i_najavu_sjedala_koje_je_igralo() {
    let seeds = [11, 22];
    let najava_pokera = 100;
    let upis_slobodna_max = 66;
    // Sjedalo 0 baci prvu kockicu i upiše, a sjedalo 1 najavi poker.
    let akcije = [1, upis_slobodna_max, najava_pokera];
    let okviri = replay_match_frames(&seeds, true, &akcije).unwrap();

    let mut prvo = GameState::new(11, postavke(true));
    let mut drugo = GameState::new(22, postavke(true));
    assert_eq!(okviri[0].dice, prvo.dice_view());
    prvo.step(Action(1)).unwrap();
    assert_eq!((okviri[1].dice, okviri[1].roll), (prvo.dice_view(), 2));
    // Nakon upisa sjedalo 0 već ima 1. bacanje svog idućeg poteza.
    prvo.step(Action(upis_slobodna_max)).unwrap();
    assert_eq!((okviri[2].dice, okviri[2].roll), (prvo.dice_view(), 1));
    assert_eq!(okviri[2].announced, None);
    drugo.step(Action(najava_pokera)).unwrap();
    assert_eq!(okviri[3].dice, drugo.dice_view());
    assert_eq!(okviri[3].announced, drugo.announced());
}

#[test]
fn isti_seed_i_isti_bot_dijele_prvo_mjesto() {
    let mut game = MultiGame::new(2, &[7, 7], Config::default()).unwrap();
    let mut zrcala = [
        GameState::new(7, Config::default()),
        GameState::new(7, Config::default()),
    ];
    while !game.is_over() {
        let sjedalo = game.current_seat() as usize;
        let a = greedy_action(&zrcala[sjedalo]);
        game.step(a).unwrap();
        zrcala[sjedalo].step(a).unwrap();
    }
    assert_eq!(game.totals()[0], game.totals()[1]);
    assert_eq!(game.ranks(), Some([1, 1, 0, 0]));
}

#[test]
fn neispravna_snimka_vraca_gresku() {
    let seeds = [1, 2, 3];
    let (game, akcije) = odigraj(&seeds, true, 5);

    let mut izmijenjena = akcije.clone();
    izmijenjena[10] = 0; // REROLL bez kockica nikad nije dopušten
    let greska = replay_match_frames(&seeds, true, &izmijenjena);
    assert_eq!(greska, Err(Error::IllegalAction(0)));

    let mut preduga = akcije.clone();
    preduga.push(1);
    let greska = replay_match_frames(&seeds, true, &preduga);
    assert_eq!(greska, Err(Error::GameOver));

    for krivi in [&[1][..], &[1, 2, 3, 4, 5][..]] {
        let greska = replay_match_frames(krivi, true, &[]);
        assert!(matches!(greska, Err(Error::InvalidConfig(_))));
    }

    // Bez slaganja kockica isti bitovi bacaju druge kockice, pa partija nije ista.
    if let Ok(okviri) = replay_match_frames(&seeds, false, &akcije) {
        assert_ne!(okviri.last().unwrap().totals, game.totals());
    }
}
