//! Vektorizirano izvođenje n partija odjednom, paralelno na `rayon` dretvama.

use crate::bots::{greedy_action, random_action};
use crate::rng::{game_seed, new_rng, splitmix64};
use crate::{
    Action, Config, Error, FLAT_OBS_DIM, GameState, N_ACTIONS, N_CELLS, N_DICE, N_ROWS, ObsDictMut,
};
use rand_pcg::Pcg64Mcg;
use rayon::prelude::*;

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BatchError {
    pub index: usize,
    pub error: Error,
}

/// Bufferi opažanja za svih n partija (komad i pripada partiji i); alocira ih pozivatelj.
pub enum ObsOut<'a> {
    Dict {
        board: &'a mut [i16],    // n · 56
        dice: &'a mut [u8],      // n · 5
        roll: &'a mut [i8],      // n
        announced: &'a mut [i8], // n
        turn: &'a mut [i16],     // n
    },
    Flat(&'a mut [f32]), // n · 164
}

/// Svi izlazi jednog `Batch::step`; slice-ove alocira pozivatelj (PyO3 sloj).
pub struct BatchOut<'a> {
    pub obs: ObsOut<'a>,
    pub final_obs: ObsOut<'a>,
    pub rewards: &'a mut [f32],
    pub terminated: &'a mut [bool],
    pub final_totals: &'a mut [i32],
    pub final_board: &'a mut [i16], // n · 56
    pub final_upper_bonus_count: &'a mut [i8],
    pub final_zero_count: &'a mut [i8],
    pub final_announce_success: &'a mut [i8],
    pub final_seed: &'a mut [u64],
}

/// Najmanji broj partija koje rayon daje jednoj dretvi odjednom. Posao po partiji je
/// malen, pa premali komadi znače da raspodjela posla traje dulje od samog posla.
/// Izmjereno za n = 4096 (ENV-05-BE korak 7).
const MIN_KOMAD: usize = 64;

/// Opažanja partija iz `games` u `out` (komad i = partija i), paralelno.
/// Uz `samo = Some(maska)` piše samo mjesta s `maska[i] == true`, a ostala puni nulama.
/// Poziva se unutar `self.pool.install(...)`.
fn write_obs_all(games: &[GameState], out: &mut ObsOut<'_>, samo: Option<&[bool]>) {
    let odabrano = |i: usize| -> bool {
        match samo {
            None => true,
            Some(maska) => maska[i],
        }
    };

    match out {
        ObsOut::Flat(buf) => {
            buf.par_chunks_mut(FLAT_OBS_DIM)
                .enumerate()
                .with_min_len(MIN_KOMAD)
                .for_each(|(i, komad)| {
                    if odabrano(i) {
                        games[i].write_obs_flat(komad);
                    } else {
                        komad.fill(0.0);
                    }
                });
        }
        ObsOut::Dict {
            board,
            dice,
            roll,
            announced,
            turn,
        } => {
            board
                .par_chunks_mut(N_CELLS)
                .zip(dice.par_chunks_mut(N_DICE))
                .zip(roll.par_iter_mut())
                .zip(announced.par_iter_mut())
                .zip(turn.par_iter_mut())
                .enumerate()
                .with_min_len(MIN_KOMAD)
                .for_each(|(i, ((((board, dice), roll), announced), turn))| {
                    if odabrano(i) {
                        let board: &mut [i16; N_CELLS] = board.try_into().unwrap();
                        let dice: &mut [u8; N_DICE] = dice.try_into().unwrap();
                        games[i].write_obs_dict(ObsDictMut {
                            board,
                            dice,
                            roll,
                            announced,
                            turn,
                        });
                    } else {
                        board.fill(0);
                        dice.fill(0);
                        *roll = 0;
                        *announced = 0;
                        *turn = 0;
                    }
                });
        }
    }
}

fn greska_akcije(game: &GameState, a: u8) -> Option<Error> {
    if a as usize >= N_ACTIONS {
        return Some(Error::InvalidAction(a));
    }
    if !game.legal_mask()[a as usize] {
        return Some(Error::IllegalAction(a));
    }
    None
}

/// Rezultati završene partije za `BatchOut`.
struct ZavrsniRezultat {
    total: i32,
    board: [i16; N_CELLS],
    upper_bonus_count: i8,
    zero_count: i8,
    announce_success: i8,
}

/// Isti brojači kao `info["episode"]` u `YambEnv` (env.py).
fn zavrsni_rezultat(game: &GameState) -> ZavrsniRezultat {
    let mut z = ZavrsniRezultat {
        total: game.total(),
        board: [0; N_CELLS],
        upper_bonus_count: 0,
        zero_count: 0,
        announce_success: 0,
    };

    for (c, stupac) in game.board().iter().enumerate() {
        for (r, &v) in stupac.iter().enumerate() {
            z.board[c * N_ROWS + r] = v;
            if v == 0 {
                z.zero_count += 1;
            }
        }
    }

    for totals in game.column_totals() {
        if totals.bonus > 0 {
            z.upper_bonus_count += 1;
        }
    }

    // Stupac najave je zadnji (indeks 3); upisan broj veći od 0 je uspjela najava
    for &v in &game.board()[3] {
        if v > 0 {
            z.announce_success += 1;
        }
    }

    z
}

/// Paničari ako `out` nema točno n komada. Prekratak buffer bi inače tiho
/// preskočio zadnje partije (paralelni zip stane na najkraćem nizu).
fn provjeri_obs_buffere(out: &ObsOut<'_>, n: usize) {
    match out {
        ObsOut::Flat(v) => assert_eq!(v.len(), n * FLAT_OBS_DIM, "obs: krivi broj elemenata"),
        ObsOut::Dict {
            board,
            dice,
            roll,
            announced,
            turn,
        } => {
            assert_eq!(board.len(), n * N_CELLS, "obs.board: krivi broj elemenata");
            assert_eq!(dice.len(), n * N_DICE, "obs.dice: krivi broj elemenata");
            assert_eq!(roll.len(), n, "obs.roll: krivi broj elemenata");
            assert_eq!(announced.len(), n, "obs.announced: krivi broj elemenata");
            assert_eq!(turn.len(), n, "obs.turn: krivi broj elemenata");
        }
    }
}

/// Paničari ako ijedan buffer u `out` nema točnu duljinu za n partija.
fn provjeri_buffere(out: &BatchOut<'_>, n: usize) {
    provjeri_obs_buffere(&out.obs, n);
    provjeri_obs_buffere(&out.final_obs, n);
    assert_eq!(out.rewards.len(), n, "rewards: krivi broj elemenata");
    assert_eq!(out.terminated.len(), n, "terminated: krivi broj elemenata");
    assert_eq!(
        out.final_totals.len(),
        n,
        "final_totals: krivi broj elemenata"
    );
    assert_eq!(
        out.final_board.len(),
        n * N_CELLS,
        "final_board: krivi broj elemenata"
    );
    assert_eq!(
        out.final_upper_bonus_count.len(),
        n,
        "final_upper_bonus_count: krivi broj elemenata"
    );
    assert_eq!(
        out.final_zero_count.len(),
        n,
        "final_zero_count: krivi broj elemenata"
    );
    assert_eq!(
        out.final_announce_success.len(),
        n,
        "final_announce_success: krivi broj elemenata"
    );
    assert_eq!(out.final_seed.len(), n, "final_seed: krivi broj elemenata");
}

/// n partija koje se igraju istovremeno, s autoresetom završenih.
pub struct Batch {
    games: Vec<GameState>, // jedna partija po mjestu
    k: Vec<u64>,           // koliko je partija već završilo na mjestu i
    rngs: Vec<Pcg64Mcg>,   // generator za sample_legal, po mjestu
    base_seed: u64,
    config: Config,
    pool: rayon::ThreadPool,
}

impl Batch {
    /// n partija; partija na mjestu i dobiva seed `game_seed(base_seed, i)`.
    /// `num_threads = 0` znači „sve jezgre”.
    pub fn new(
        n: usize,
        base_seed: u64,
        config: Config,
        num_threads: usize,
    ) -> Result<Self, Error> {
        if n == 0 {
            return Err(Error::InvalidConfig(
                "num_envs mora biti veći ili jednak 1".to_string(),
            ));
        }

        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(num_threads)
            .build()
            .map_err(|e| Error::InvalidConfig(e.to_string()))?;

        let mut games = Vec::with_capacity(n);
        let mut rngs = Vec::with_capacity(n);

        for i in 0..n {
            let seed = game_seed(base_seed, i as u64);
            games.push(GameState::new(seed, config));
            rngs.push(new_rng(splitmix64(seed)));
        }

        let k = vec![0; n];

        Ok(Batch {
            games,
            k,
            rngs,
            base_seed,
            config,
            pool,
        })
    }

    pub fn num_envs(&self) -> usize {
        self.games.len()
    }

    /// Sve partije ispočetka, kao u `new` (k = 0, isti seedovi).
    pub fn reset_all(&mut self) {
        for i in 0..self.games.len() {
            let seed = game_seed(self.base_seed, i as u64);
            self.games[i] = GameState::new(seed, self.config);
            self.rngs[i] = new_rng(splitmix64(seed));
            self.k[i] = 0;
        }
    }

    /// Trenutna opažanja svih partija u `out` (PyO3 sloj tako puni početna opažanja).
    pub fn write_obs(&self, out: &mut ObsOut<'_>) {
        provjeri_obs_buffere(out, self.games.len());
        self.pool.install(|| write_obs_all(&self.games, out, None));
    }

    /// Provjera svih akcija prije koraka: ili su sve ispravne i dopuštene, ili se ništa ne mijenja.
    fn provjeri(&self, actions: &[u8]) -> Result<(), BatchError> {
        if actions.len() != self.games.len() {
            return Err(BatchError {
                index: 0,
                error: Error::InvalidAction(0),
            });
        }

        let prva_greska = self.pool.install(|| {
            // map: ako ima greške (Some), doda joj indeks mjesta; None ostaje None
            actions.par_iter().enumerate().find_map_first(|(i, &a)| {
                greska_akcije(&self.games[i], a).map(|error| BatchError { index: i, error })
            })
        });

        match prva_greska {
            Some(greska) => Err(greska),
            None => Ok(()),
        }
    }

    /// Jedan korak svih n partija s autoresetom završenih (SAME_STEP).
    pub fn step(&mut self, actions: &[u8], out: &mut BatchOut<'_>) -> Result<(), BatchError> {
        // 1. Sve akcije ispravne, ili se ništa ne mijenja
        // Krivi bufferi su programska greška pozivatelja (panic), a krive akcije greška korisnika (Err)
        provjeri_buffere(out, self.games.len());
        self.provjeri(actions)?;

        let n = self.games.len() as u64;
        let base_seed = self.base_seed;
        let config = self.config;
        let games = &mut self.games;
        let k = &mut self.k;

        // 2. Sve ostalo u našem bazenu dretvi
        self.pool.install(|| {
            // 3. Prolaz A: korak svake partije, nagrada, terminated i završni rezultati
            let prolaz_a = (
                games.par_iter_mut(),
                actions.par_iter(),
                out.rewards.par_iter_mut(),
                out.terminated.par_iter_mut(),
                out.final_totals.par_iter_mut(),
                out.final_board.par_chunks_mut(N_CELLS),
                out.final_upper_bonus_count.par_iter_mut(),
                out.final_zero_count.par_iter_mut(),
                out.final_announce_success.par_iter_mut(),
                out.final_seed.par_iter_mut(),
            );
            prolaz_a.into_par_iter().with_min_len(MIN_KOMAD).for_each(
                |(game, &a, reward, terminated, total, board, bonus, zeros, announce, seed)| {
                    let ishod = game.step(Action(a)).expect("akcija je provjerena");
                    *reward = ishod.reward as f32;
                    *terminated = ishod.done;

                    if ishod.done {
                        let z = zavrsni_rezultat(game);
                        *total = z.total;
                        board.copy_from_slice(&z.board);
                        *bonus = z.upper_bonus_count;
                        *zeros = z.zero_count;
                        *announce = z.announce_success;
                        *seed = game.seed();
                    } else {
                        *total = 0;
                        board.fill(-1);
                        *bonus = 0;
                        *zeros = 0;
                        *announce = 0;
                        *seed = 0;
                    }
                },
            );

            // 4. Završna opažanja, prije autoreseta
            write_obs_all(games, &mut out.final_obs, Some(&*out.terminated));

            // 5. Autoreset završenih mjesta
            let prolaz_b = (
                games.par_iter_mut(),
                k.par_iter_mut(),
                out.terminated.par_iter(),
            );
            prolaz_b
                .into_par_iter()
                .enumerate()
                .with_min_len(MIN_KOMAD)
                .for_each(|(i, (game, k_i, &gotovo))| {
                    if gotovo {
                        *k_i += 1;
                        let seed = game_seed(base_seed, i as u64 + *k_i * n);
                        *game = GameState::new(seed, config);
                    }
                });

            // 6. Nova opažanja svih mjesta
            write_obs_all(games, &mut out.obs, None);
        });

        Ok(())
    }

    /// Maske dopuštenih akcija svih partija u `out` (n · 102, komad i = partija i).
    pub fn legal_masks(&self, out: &mut [bool]) {
        assert_eq!(
            out.len(),
            self.games.len() * N_ACTIONS,
            "maske: krivi broj elemenata"
        );
        self.pool.install(|| {
            out.par_chunks_mut(N_ACTIONS)
                .enumerate()
                .with_min_len(MIN_KOMAD)
                .for_each(|(i, komad)| {
                    komad.copy_from_slice(&self.games[i].legal_mask());
                });
        });
    }

    /// Nasumična dopuštena akcija za svaku partiju, s RNG-om tog mjesta.
    pub fn sample_legal(&mut self, out: &mut [u8]) {
        assert_eq!(out.len(), self.games.len(), "akcije: krivi broj elemenata");
        let games = &self.games;
        let rngs = &mut self.rngs;

        self.pool.install(|| {
            let mjesta = (games.par_iter(), rngs.par_iter_mut(), out.par_iter_mut());
            mjesta
                .into_par_iter()
                .with_min_len(MIN_KOMAD)
                .for_each(|(game, rng, akcija)| {
                    let maska = game.legal_mask();
                    *akcija = random_action(&maska, rng).0;
                })
        })
    }

    /// Pohlepna akcija za svaku partiju u `out` (n), paralelno.
    pub fn greedy_into(&self, out: &mut [u8]) {
        assert_eq!(out.len(), self.games.len(), "akcije: krivi broj elemenata");
        self.pool.install(|| {
            out.par_iter_mut()
                .zip(self.games.par_iter())
                .for_each(|(akcija, game)| *akcija = greedy_action(game).0);
        });
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Vlastiti bufferi za `BatchOut` (u Pythonu ih alocira PyO3 sloj).
    struct Bufferi {
        obs: Vec<f32>,
        final_obs: Vec<f32>,
        rewards: Vec<f32>,
        terminated: Vec<bool>,
        final_totals: Vec<i32>,
        final_board: Vec<i16>,
        bonus: Vec<i8>,
        nule: Vec<i8>,
        najave: Vec<i8>,
        final_seed: Vec<u64>,
    }

    impl Bufferi {
        fn novi(n: usize) -> Bufferi {
            Bufferi {
                obs: vec![0.0; n * FLAT_OBS_DIM],
                final_obs: vec![0.0; n * FLAT_OBS_DIM],
                rewards: vec![0.0; n],
                terminated: vec![false; n],
                final_totals: vec![0; n],
                final_board: vec![0; n * N_CELLS],
                bonus: vec![0; n],
                nule: vec![0; n],
                najave: vec![0; n],
                final_seed: vec![0; n],
            }
        }

        fn out(&mut self) -> BatchOut<'_> {
            BatchOut {
                obs: ObsOut::Flat(&mut self.obs),
                final_obs: ObsOut::Flat(&mut self.final_obs),
                rewards: &mut self.rewards,
                terminated: &mut self.terminated,
                final_totals: &mut self.final_totals,
                final_board: &mut self.final_board,
                final_upper_bonus_count: &mut self.bonus,
                final_zero_count: &mut self.nule,
                final_announce_success: &mut self.najave,
                final_seed: &mut self.final_seed,
            }
        }
    }

    /// Ravna opažanja svih partija, za usporedbu stanja.
    fn opazanja(b: &Batch) -> Vec<f32> {
        let mut v = vec![0.0; b.num_envs() * FLAT_OBS_DIM];
        b.write_obs(&mut ObsOut::Flat(&mut v));
        v
    }

    /// Ravno opažanje nove partije sa seedom `seed`.
    fn opazanje_nove(seed: u64) -> Vec<f32> {
        let mut v = vec![0.0; FLAT_OBS_DIM];
        GameState::new(seed, Config::default()).write_obs_flat(&mut v);
        v
    }

    #[test]
    fn new_odbija_nula_partija() {
        let greska = Batch::new(0, 1, Config::default(), 1).err();
        assert!(matches!(greska, Some(Error::InvalidConfig(_))));
    }

    #[test]
    fn pogresne_akcije_ne_mijenjaju_nijednu_partiju() {
        let n = 4;
        let mut b = Batch::new(n, 7, Config::default(), 2).unwrap();
        let mut buf = Bufferi::novi(n);
        let mut dobre = vec![0; n];
        b.sample_legal(&mut dobre);
        let prije = opazanja(&b);

        // kriva duljina
        let greska = b.step(&dobre[..3], &mut buf.out()).unwrap_err();
        assert_eq!(
            greska,
            BatchError {
                index: 0,
                error: Error::InvalidAction(0)
            }
        );

        // akcija koja ne postoji na mjestu 1
        let mut akcije = dobre.clone();
        akcije[1] = 102;
        let greska = b.step(&akcije, &mut buf.out()).unwrap_err();
        assert_eq!(
            greska,
            BatchError {
                index: 1,
                error: Error::InvalidAction(102)
            }
        );

        // nedopuštene akcije na mjestima 2 i 3: javlja se prvo mjesto
        let mut akcije = dobre.clone();
        akcije[2] = 0;
        akcije[3] = 0;
        let greska = b.step(&akcije, &mut buf.out()).unwrap_err();
        assert_eq!(
            greska,
            BatchError {
                index: 2,
                error: Error::IllegalAction(0)
            }
        );

        // nijedna partija se nije pomaknula, a ispravan korak i dalje prolazi
        assert_eq!(opazanja(&b), prije);
        b.step(&dobre, &mut buf.out()).unwrap();
        assert_ne!(opazanja(&b), prije);
    }

    #[test]
    #[should_panic(expected = "rewards: krivi broj elemenata")]
    fn step_odbija_prekratak_buffer() {
        let mut b = Batch::new(4, 1, Config::default(), 1).unwrap();
        let mut buf = Bufferi::novi(4);
        buf.rewards.pop();
        let mut akcije = vec![0; 4];
        b.sample_legal(&mut akcije);
        let _ = b.step(&akcije, &mut buf.out());
    }

    #[test]
    fn autoreset_daje_seed_i_plus_k_puta_n() {
        let (n, base_seed, mjesto) = (3, 5, 1);
        let mut b = Batch::new(n, base_seed, Config::default(), 2).unwrap();
        let mut buf = Bufferi::novi(n);
        let mut akcije = vec![0; n];
        let mut zavrsene = 0;

        while zavrsene < 2 {
            b.sample_legal(&mut akcije);
            b.step(&akcije, &mut buf.out()).unwrap();

            for i in 0..n {
                let ploca = &buf.final_board[i * N_CELLS..(i + 1) * N_CELLS];
                if buf.terminated[i] {
                    // završena partija: puna ploča i njezini rezultati
                    assert!(ploca.iter().all(|&v| v >= 0));
                    assert!(buf.final_totals[i] > 0);
                } else {
                    // ostala mjesta: prazna ploča i nule
                    assert!(ploca.iter().all(|&v| v == -1));
                    assert_eq!(buf.final_seed[i], 0);
                }
            }

            if buf.terminated[mjesto] {
                zavrsene += 1;
                let k = zavrsene as u64;
                // završila je partija k − 1, a nova je partija k na tom mjestu
                let stari_seed = game_seed(base_seed, mjesto as u64 + (k - 1) * n as u64);
                let novi_seed = game_seed(base_seed, mjesto as u64 + k * n as u64);
                assert_eq!(buf.final_seed[mjesto], stari_seed);

                let komad = mjesto * FLAT_OBS_DIM..(mjesto + 1) * FLAT_OBS_DIM;
                assert_eq!(buf.obs[komad.clone()], opazanje_nove(novi_seed)[..]);
                assert!(buf.final_obs[komad].iter().any(|&x| x != 0.0));
            }
        }
    }

    #[test]
    fn isti_rezultat_s_1_i_4_dretve() {
        let n = 16;

        // Dict opažanja, da se provjeri i ta grana write_obs_all
        let odigraj = |num_threads: usize| {
            let mut b = Batch::new(n, 3, Config::default(), num_threads).unwrap();
            let mut buf = Bufferi::novi(n);
            let mut board = vec![0; n * N_CELLS];
            let mut dice = vec![0; n * N_DICE];
            let mut roll = vec![0; n];
            let mut announced = vec![0; n];
            let mut turn = vec![0; n];
            let mut akcije = vec![0; n];
            let mut nagrade = Vec::new();

            for _ in 0..300 {
                b.sample_legal(&mut akcije);
                let mut out = buf.out();
                out.obs = ObsOut::Dict {
                    board: &mut board,
                    dice: &mut dice,
                    roll: &mut roll,
                    announced: &mut announced,
                    turn: &mut turn,
                };
                b.step(&akcije, &mut out).unwrap();
                nagrade.extend_from_slice(&buf.rewards);
            }

            let mut maske = vec![false; n * N_ACTIONS];
            b.legal_masks(&mut maske);
            (nagrade, board, dice, roll, maske, buf.final_seed)
        };

        assert_eq!(odigraj(1), odigraj(4));
    }

    #[test]
    fn reset_all_vraca_pocetne_partije() {
        let n = 4;
        let mut b = Batch::new(n, 9, Config::default(), 1).unwrap();
        let pocetak = opazanja(&b);
        let mut buf = Bufferi::novi(n);
        let mut akcije = vec![0; n];
        for _ in 0..200 {
            b.sample_legal(&mut akcije);
            b.step(&akcije, &mut buf.out()).unwrap();
        }

        b.reset_all();

        assert_eq!(opazanja(&b), pocetak);
    }

    #[test]
    fn legal_masks_i_sample_legal_se_slazu() {
        let n = 8;
        let mut b = Batch::new(n, 11, Config::default(), 2).unwrap();
        let mut maske = vec![false; n * N_ACTIONS];
        let mut akcije = vec![0; n];

        b.legal_masks(&mut maske);
        b.sample_legal(&mut akcije);

        for i in 0..n {
            assert!(maske[i * N_ACTIONS + akcije[i] as usize]);
        }
    }
}
