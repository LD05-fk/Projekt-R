//! Integracijski testovi CORE-05: opažanje u rječničkom (`write_obs_dict`) i ravnom
//! (`write_obs_flat`) obliku. Raspored ravnog oblika je iz `data-model.md` §Opažanje:
//! 0–55 popunjenost, 56–111 bodovi / `MAX_SCORE`, 112–141 kockice (one-hot po
//! kockici), 142–144 bacanje, 145–158 najavljeni redak, 159 „nema najave”,
//! 160–163 gornji zbroj stupca / 105.

use std::ops::Range;

use rand::{RngExt, SeedableRng};
use rand_pcg::Pcg64Mcg;

use yamb_core::rng::{game_seed, splitmix64};
use yamb_core::testing::{MAX_SCORE, set_dice};
use yamb_core::{
    Action, ActionKind, Column, Config, FLAT_OBS_DIM, GameState, N_ACTIONS, N_CELLS, N_DICE,
    ObsDictMut, Row,
};

/// Upis trisa u slobodni stupac (32 + 2·14 + 9)
const UPIS_SLOBODNA_TRIS: u8 = 69;
/// Najava yamba (88 + 13)
const NAJAVI_YAMB: u8 = 101;

/// Indeks polja (slobodni, tris) u opažanju: 2·14 + 9
const K_SLOBODNA_TRIS: usize = 37;

const POPUNJENOST: Range<usize> = 0..56;
const BODOVI: Range<usize> = 56..112;
const KOCKICE: Range<usize> = 112..142;
const BACANJE: Range<usize> = 142..145;
const NAJAVA: Range<usize> = 145..160;
const GORNJI_ZBROJ: Range<usize> = 160..164;

const OSNOVNI_SEED: u64 = 20261019;
const BROJ_PARTIJA: u64 = 1000;
const NAJVISE_KORAKA: usize = 56 * 4;

fn nesortirane() -> Config {
    Config {
        sort_dice: false,
        ..Config::default()
    }
}

// ---------------------------------------------------------------------------
// Pomoćne funkcije
// ---------------------------------------------------------------------------

/// Rječnički oblik opažanja kao obične vrijednosti
#[derive(Debug, PartialEq)]
struct Dict {
    board: [i16; N_CELLS],
    dice: [u8; N_DICE],
    roll: i8,
    announced: i8,
    turn: i16,
}

fn dict(s: &GameState) -> Dict {
    let mut d = Dict {
        board: [0; N_CELLS],
        dice: [0; N_DICE],
        roll: 0,
        announced: 0,
        turn: 0,
    };
    s.write_obs_dict(ObsDictMut {
        board: &mut d.board,
        dice: &mut d.dice,
        roll: &mut d.roll,
        announced: &mut d.announced,
        turn: &mut d.turn,
    });
    d
}

fn flat(s: &GameState) -> [f32; FLAT_OBS_DIM] {
    let mut out = [0.0; FLAT_OBS_DIM];
    s.write_obs_flat(&mut out);
    out
}

/// Indeksi na kojima je vrijednost različita od 0.0
fn nenulti(out: &[f32]) -> Vec<usize> {
    (0..out.len()).filter(|&k| out[k] != 0.0).collect()
}

/// Nova partija s kockicama koje su pale kao `[6,2,5,2,1]`
fn nova_partija(config: Config) -> GameState {
    let mut s = GameState::new(1, config);
    set_dice(&mut s, [6, 2, 5, 2, 1]);
    s
}

fn oznaka(a: u8) -> String {
    match Action::decode(a) {
        Ok(ActionKind::Reroll { mask }) => format!("{a} (REROLL {mask:05b})"),
        Ok(ActionKind::Write { col, row }) => format!("{a} (upis {col:?} {row:?})"),
        Ok(ActionKind::Announce { row }) => format!("{a} (ANNOUNCE {row:?})"),
        Err(_) => format!("{a} (neispravna)"),
    }
}

/// Jednoliki izbor jedne od dopuštenih akcija
fn nasumicna_akcija(s: &GameState, rng: &mut Pcg64Mcg) -> u8 {
    let m = s.legal_mask();
    let dopustene: Vec<u8> = (0..N_ACTIONS as u8).filter(|&a| m[a as usize]).collect();
    dopustene[rng.random_range(0..dopustene.len())]
}

/// Provjera ravnog opažanja jednog stanja; vraća opis prve greške
fn provjeri_flat(s: &GameState, out: &[f32; FLAT_OBS_DIM]) -> Result<(), String> {
    let jedinice = |r: Range<usize>| out[r].iter().filter(|&&v| v == 1.0).count();
    let nule_i_jedinice = |r: Range<usize>| out[r].iter().all(|&v| v == 0.0 || v == 1.0);

    for i in 0..N_DICE {
        let blok = KOCKICE.start + i * 6..KOCKICE.start + (i + 1) * 6;
        if jedinice(blok.clone()) != 1 || !nule_i_jedinice(blok) {
            return Err(format!("kockica {i} nije one-hot"));
        }
    }
    if jedinice(KOCKICE) != 5 {
        return Err("u 112–141 nije točno 5 jedinica".into());
    }
    if jedinice(BACANJE) != 1 || !nule_i_jedinice(BACANJE) {
        return Err("bacanje 142–144 nije one-hot".into());
    }
    if jedinice(NAJAVA) != 1 || !nule_i_jedinice(NAJAVA) {
        return Err("najava 145–159 nije one-hot".into());
    }
    if !nule_i_jedinice(POPUNJENOST) {
        return Err("popunjenost 0–55 nije 0 ili 1".into());
    }
    for k in BODOVI.chain(GORNJI_ZBROJ) {
        if !(0.0..=1.0).contains(&out[k]) {
            return Err(format!("out[{k}] = {} nije u [0, 1]", out[k]));
        }
    }

    // ravni oblik se slaže s rječničkim
    let d = dict(s);
    for k in POPUNJENOST {
        if (out[k] == 1.0) != (d.board[k] >= 0) {
            return Err(format!(
                "popunjenost polja {k} ne odgovara ploči {}",
                d.board[k]
            ));
        }
        let bodovi = if d.board[k] >= 0 {
            d.board[k] as f32 / MAX_SCORE[k % 14] as f32
        } else {
            0.0
        };
        if out[BODOVI.start + k] != bodovi {
            return Err(format!(
                "bodovi polja {k}: {} umjesto {bodovi} (ploča {})",
                out[BODOVI.start + k],
                d.board[k]
            ));
        }
    }
    for (i, &v) in d.dice.iter().enumerate() {
        if out[KOCKICE.start + i * 6 + v as usize - 1] != 1.0 {
            return Err(format!("kockica {i} ({v}) ne odgovara dict obliku"));
        }
    }
    if out[BACANJE.start + d.roll as usize - 1] != 1.0 {
        return Err(format!("bacanje {} ne odgovara dict obliku", d.roll));
    }
    let najava = if d.announced < 0 {
        NAJAVA.end - 1
    } else {
        NAJAVA.start + d.announced as usize
    };
    if out[najava] != 1.0 {
        return Err(format!("najava {} ne odgovara dict obliku", d.announced));
    }
    if d.turn != s.filled() as i16 {
        return Err(format!("turn {} != filled {}", d.turn, s.filled()));
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// Testovi
// ---------------------------------------------------------------------------

#[test]
fn konstante_akcija() {
    assert_eq!(
        Action::decode(UPIS_SLOBODNA_TRIS),
        Ok(ActionKind::Write {
            col: Column::Free,
            row: Row::Trips
        })
    );
    assert_eq!(
        Action::decode(NAJAVI_YAMB),
        Ok(ActionKind::Announce { row: Row::Yamb })
    );
    assert_eq!(
        K_SLOBODNA_TRIS,
        Column::Free as usize * 14 + Row::Trips as usize
    );
}

/// D23 dict oblik ima kockice iz `dice_view()`: složene uz `sort_dice`, inače kako su pale
#[test]
fn dict_nova_partija() {
    for (config, kockice) in [
        (Config::default(), [1, 2, 2, 5, 6]),
        (nesortirane(), [6, 2, 5, 2, 1]),
    ] {
        let s = nova_partija(config);

        assert_eq!(
            dict(&s),
            Dict {
                board: [-1; N_CELLS],
                dice: kockice,
                roll: 1,
                announced: -1,
                turn: 0,
            },
            "sort_dice {}",
            config.sort_dice
        );
    }
}

/// Nova partija, kockice `[1,2,2,5,6]`: jedinice točno na 112, 119, 125, 134, 141
/// (kockice), 142 (1. bacanje) i 159 (nema najave)
#[test]
fn flat_nova_partija() {
    let s = nova_partija(Config::default());

    assert_eq!(nenulti(&flat(&s)), [112, 119, 125, 134, 141, 142, 159]);
    assert!(flat(&s).iter().all(|&v| v == 0.0 || v == 1.0));
}

/// Upis trisa 35 u slobodni stupac: popunjenost i bodovi 35/38 na indeksu polja 37
#[test]
fn upis_trisa_u_slobodni_stupac() {
    let mut s = GameState::new(1, Config::default());
    set_dice(&mut s, [5, 5, 5, 1, 2]);

    s.step(Action(UPIS_SLOBODNA_TRIS)).unwrap();

    let out = flat(&s);
    assert_eq!(out[K_SLOBODNA_TRIS], 1.0);
    assert_eq!(out[BODOVI.start + K_SLOBODNA_TRIS], 35.0 / 38.0);
    assert_eq!(nenulti(&out[..112]), [37, 93]);

    let d = dict(&s);
    assert_eq!(d.board[K_SLOBODNA_TRIS], 35);
    assert_eq!(d.board.iter().filter(|&&v| v == -1).count(), N_CELLS - 1);
    assert_eq!(d.turn, 1);
    assert_eq!(d.roll, 1);
}

/// Najava yamba: jedinica na 145 + 13 = 158, a „nema najave” (159) je 0.0
#[test]
fn najava_yamba() {
    let mut s = nova_partija(Config::default());

    s.step(Action(NAJAVI_YAMB)).unwrap();

    let out = flat(&s);
    assert_eq!(out[158], 1.0);
    assert_eq!(out[159], 0.0);
    assert_eq!(nenulti(&out[NAJAVA]), [13]);
    assert_eq!(dict(&s).announced, 13);
}

/// U nasumičnim partijama (pola sa složenim, pola s nesloženim kockicama) opažanje je
/// ispravno u početnom stanju i nakon svakog koraka, uključujući kraj partije
#[test]
fn nasumicne_partije_opazanje_nakon_svakog_koraka() {
    for i in 0..BROJ_PARTIJA {
        let seed = game_seed(OSNOVNI_SEED, i);
        let config = if i % 2 == 0 {
            Config::default()
        } else {
            nesortirane()
        };
        let mut s = GameState::new(seed, config);
        let mut politika = Pcg64Mcg::seed_from_u64(splitmix64(seed));
        let mut akcije: Vec<u8> = Vec::new();
        let mut out = [0.0; FLAT_OBS_DIM];

        loop {
            // isti buffer kroz cijelu partiju, kao u petlji okružja
            s.write_obs_flat(&mut out);
            if let Err(e) = provjeri_flat(&s, &out) {
                panic!(
                    "{e}\nseed {seed}, sort_dice {}, korak {}\nakcije: {:?}\nzadnja: {}",
                    config.sort_dice,
                    akcije.len(),
                    akcije,
                    akcije.last().map_or("-".into(), |&a| oznaka(a))
                );
            }
            if s.is_over() {
                break;
            }
            assert!(akcije.len() < NAJVISE_KORAKA, "seed {seed}: predugo");
            let a = nasumicna_akcija(&s, &mut politika);
            akcije.push(a);
            s.step(Action(a)).unwrap();
        }

        assert_eq!(nenulti(&out[POPUNJENOST]).len(), N_CELLS, "seed {seed}");
    }
}
