//! Integracijski testovi CORE-06: poštenost kockica i `random_action` (hi-kvadrat).
//! Prva bacanja, ponovna bacanja i izbor nasumične akcije uspoređuju se s teorijskom
//! razdiobom na razini značajnosti 0,001. Seedovi su fiksni (`game_seed(777, i)`), pa su
//! testovi ponovljivi i ne trepere. U CI-ju se vrte smanjene verzije (1 000 000 bacanja),
//! a pune (10 000 000) imaju `#[ignore]`:
//! `cargo test --release -p yamb-core --test fairness -- --ignored --nocapture`.

use rand::SeedableRng;
use rand_pcg::Pcg64Mcg;

use yamb_core::bots::random_action;
use yamb_core::rng::game_seed;
use yamb_core::{Action, Config, GameState, N_ACTIONS, RewardMode};

/// Osnovni seed partija u ovim testovima
const SEED: u64 = 777;
/// Broj bacanja u smanjenoj (CI) verziji
const MALO: u64 = 1_000_000;
/// Broj bacanja u punoj verziji (`--ignored`)
const PUNO: u64 = 10_000_000;

// Kritične vrijednosti χ² za razinu 0,001 (kvantil 0,999), izvor:
// scipy.stats.chi2.ppf(0.999, df) za df = 3, 5 i 251.
/// 3 stupnja slobode (4 dopuštene akcije)
const HI2_3: f64 = 16.266;
/// 5 stupnjeva slobode (6 vrijednosti kockice)
const HI2_5: f64 = 20.515;
/// 251 stupanj slobode (252 multiskupa od 5 kockica)
const HI2_251: f64 = 325.97;

/// Šest vrijednosti kockice su jednako vjerojatne
const JEDNOLIKO_6: [f64; 6] = [1.0 / 6.0; 6];

fn postavke(sort_dice: bool) -> Config {
    Config {
        sort_dice,
        reward_mode: RewardMode::Dense,
    }
}

fn nacin(sort_dice: bool) -> &'static str {
    if sort_dice { "složeno" } else { "nesloženo" }
}

/// χ² = Σ (opaženo − očekivano)² / očekivano, uz očekivano = n · p
fn hi_kvadrat(opazeno: &[u64], vjerojatnosti: &[f64]) -> f64 {
    assert_eq!(opazeno.len(), vjerojatnosti.len());
    let n: u64 = opazeno.iter().sum();
    opazeno
        .iter()
        .zip(vjerojatnosti)
        .map(|(&o, &p)| {
            let e = n as f64 * p;
            (o as f64 - e).powi(2) / e
        })
        .sum()
}

/// Ispiše χ² (vidljivo uz `--nocapture`) i provjeri da je ispod kritične vrijednosti
fn provjeri(naziv: &str, hi2: f64, kriticna: f64) {
    println!("{naziv}: χ² = {hi2:.2} (kritična {kriticna})");
    assert!(hi2 < kriticna, "{naziv}: χ² = {hi2:.2} ≥ {kriticna}");
}

// ---------------------------------------------------------------------------
// Multiskupovi: 252 neopadajuće petorke kockica
// ---------------------------------------------------------------------------

/// Kod petorke kockica u bazi 6 (0..7776)
fn kod(kockice: &[u8; 5]) -> usize {
    kockice.iter().fold(0, |k, &d| k * 6 + (d as usize - 1))
}

/// Sve neopadajuće petorke i njihove vjerojatnosti `5! / ∏ c_v! / 6⁵`
/// (`c_v` = koliko puta se vrijednost v pojavljuje)
fn multiskupovi() -> Vec<([u8; 5], f64)> {
    let faktorijel = |n: u8| (1..=n as u32).product::<u32>() as f64;
    let mut svi = Vec::new();
    for a in 1..=6 {
        for b in a..=6 {
            for c in b..=6 {
                for d in c..=6 {
                    for e in d..=6 {
                        let petorka = [a, b, c, d, e];
                        let mut broj = [0u8; 7];
                        for v in petorka {
                            broj[v as usize] += 1;
                        }
                        let nazivnik: f64 = broj.iter().map(|&c| faktorijel(c)).product();
                        svi.push((petorka, faktorijel(5) / nazivnik / 7776.0));
                    }
                }
            }
        }
    }
    svi
}

/// Brojač multiskupova: kockice se slože i broje po kodu
struct BrojacMultiskupova {
    po_kodu: Vec<u64>,
}

impl BrojacMultiskupova {
    fn new() -> Self {
        BrojacMultiskupova {
            po_kodu: vec![0; 7776],
        }
    }

    fn dodaj(&mut self, kockice: [u8; 5]) {
        let mut slozene = kockice;
        slozene.sort();
        self.po_kodu[kod(&slozene)] += 1;
    }

    /// χ² prema teorijskoj razdiobi 252 multiskupa
    fn hi_kvadrat(&self) -> f64 {
        let (opazeno, vjerojatnosti): (Vec<u64>, Vec<f64>) = multiskupovi()
            .iter()
            .map(|(m, p)| (self.po_kodu[kod(m)], *p))
            .unzip();
        assert_eq!(
            opazeno.iter().sum::<u64>(),
            self.po_kodu.iter().sum::<u64>(),
            "prebrojana petorka nije među 252 multiskupa"
        );
        hi_kvadrat(&opazeno, &vjerojatnosti)
    }
}

#[test]
fn teorijska_razdioba_multiskupova() {
    let svi = multiskupovi();
    assert_eq!(svi.len(), 252);
    let zbroj: f64 = svi.iter().map(|(_, p)| p).sum();
    assert!((zbroj - 1.0).abs() < 1e-12, "Σp = {zbroj}");
    // pet istih: 1 način, sve različite (npr. 1-2-3-4-5): 5! = 120 načina
    assert_eq!(svi[0], ([1, 1, 1, 1, 1], 1.0 / 7776.0));
    let skala = svi.iter().find(|(m, _)| *m == [1, 2, 3, 4, 5]).unwrap();
    assert_eq!(skala.1, 120.0 / 7776.0);
}

// ---------------------------------------------------------------------------
// Prvo bacanje
// ---------------------------------------------------------------------------

/// Nesloženo prvo bacanje: vrijednosti na svakoj od 5 pozicija su jednolike
fn prvo_bacanje_po_poziciji(n: u64) {
    let mut broj = [[0u64; 6]; 5];
    for i in 0..n {
        let kockice = GameState::new(game_seed(SEED, i), postavke(false)).dice_view();
        for (poz, &d) in kockice.iter().enumerate() {
            broj[poz][d as usize - 1] += 1;
        }
    }
    for (poz, b) in broj.iter().enumerate() {
        let naziv = format!("prvo bacanje, pozicija {poz} ({n})");
        provjeri(&naziv, hi_kvadrat(b, &JEDNOLIKO_6), HI2_5);
    }
}

/// Multiskup prvog bacanja odgovara teorijskoj razdiobi
fn prvo_bacanje_multiskup(n: u64, sort_dice: bool) {
    let mut brojac = BrojacMultiskupova::new();
    for i in 0..n {
        brojac.dodaj(GameState::new(game_seed(SEED, i), postavke(sort_dice)).dice_view());
    }
    let naziv = format!("prvo bacanje, multiskup, {} ({n})", nacin(sort_dice));
    provjeri(&naziv, brojac.hi_kvadrat(), HI2_251);
}

#[test]
fn prvo_bacanje_po_poziciji_1m() {
    prvo_bacanje_po_poziciji(MALO);
}

#[test]
#[ignore = "puna verzija, pokreće se lokalno u release načinu"]
fn prvo_bacanje_po_poziciji_10m() {
    prvo_bacanje_po_poziciji(PUNO);
}

#[test]
fn prvo_bacanje_multiskup_1m() {
    prvo_bacanje_multiskup(MALO, false);
    prvo_bacanje_multiskup(MALO, true);
}

#[test]
#[ignore = "puna verzija, pokreće se lokalno u release načinu"]
fn prvo_bacanje_multiskup_10m() {
    prvo_bacanje_multiskup(PUNO, false);
    prvo_bacanje_multiskup(PUNO, true);
}

// ---------------------------------------------------------------------------
// Ponovno bacanje
// ---------------------------------------------------------------------------

/// Složeni prikaz: ponovno bacanje jedne kockice (`maska` 1 = najmanja, 16 = najveća).
/// Nova vrijednost je multiskup poslije bacanja bez četiri zadržane kockice.
fn ponovno_jedna_slozeno(n: u64, maska: u8) {
    let baca = maska.trailing_zeros() as usize;
    let mut broj = [0u64; 6];
    for i in 0..n {
        let seed = game_seed(SEED, i);
        let mut s = GameState::new(seed, postavke(true));
        let prije = s.dice_view();
        s.step(Action(maska)).unwrap();

        // razlika broja pojavljivanja: poslije − zadržane
        let mut razlika = [0i32; 7];
        for d in s.dice_view() {
            razlika[d as usize] += 1;
        }
        for (poz, &d) in prije.iter().enumerate() {
            if poz != baca {
                razlika[d as usize] -= 1;
            }
        }
        assert!(
            razlika[1..].iter().all(|&r| r == 0 || r == 1) && razlika.iter().sum::<i32>() == 1,
            "seed {seed}: zadržane kockice {prije:?} bez pozicije {baca} nisu u {:?}",
            s.dice_view()
        );
        let nova = razlika.iter().position(|&r| r == 1).unwrap();
        broj[nova - 1] += 1;
    }
    let naziv = format!("ponovno bacanje {maska:05b}, složeno ({n})");
    provjeri(&naziv, hi_kvadrat(&broj, &JEDNOLIKO_6), HI2_5);
}

/// Ponovno bacanje svih pet kockica (`step(31)`): multiskup poslije je kao prvo bacanje
fn ponovno_sve(n: u64, sort_dice: bool) {
    let mut brojac = BrojacMultiskupova::new();
    for i in 0..n {
        let mut s = GameState::new(game_seed(SEED, i), postavke(sort_dice));
        s.step(Action(31)).unwrap();
        brojac.dodaj(s.dice_view());
    }
    let naziv = format!("ponovno bacanje svih, {} ({n})", nacin(sort_dice));
    provjeri(&naziv, brojac.hi_kvadrat(), HI2_251);
}

#[test]
fn ponovno_najmanja_i_najveca_1m() {
    ponovno_jedna_slozeno(MALO, 1);
    ponovno_jedna_slozeno(MALO, 16);
}

#[test]
#[ignore = "puna verzija, pokreće se lokalno u release načinu"]
fn ponovno_najmanja_i_najveca_10m() {
    ponovno_jedna_slozeno(PUNO, 1);
    ponovno_jedna_slozeno(PUNO, 16);
}

#[test]
fn ponovno_sve_1m() {
    ponovno_sve(MALO, false);
    ponovno_sve(MALO, true);
}

#[test]
#[ignore = "puna verzija, pokreće se lokalno u release načinu"]
fn ponovno_sve_10m() {
    ponovno_sve(PUNO, false);
    ponovno_sve(PUNO, true);
}

// ---------------------------------------------------------------------------
// random_action
// ---------------------------------------------------------------------------

#[test]
fn random_action_jednoliko() {
    let dopustene = [1, 32, 60, 97];
    let mut maska = [false; N_ACTIONS];
    for a in dopustene {
        maska[a] = true;
    }
    let mut rng = Pcg64Mcg::seed_from_u64(game_seed(SEED, 0));
    let mut broj = [0u64; 4];
    for _ in 0..400_000 {
        let Action(a) = random_action(&maska, &mut rng);
        let k = dopustene
            .iter()
            .position(|&d| d == a as usize)
            .unwrap_or_else(|| panic!("random_action vratio nedopuštenu akciju {a}"));
        broj[k] += 1;
    }
    provjeri(
        "random_action {1, 32, 60, 97}",
        hi_kvadrat(&broj, &[0.25; 4]),
        HI2_3,
    );
}
