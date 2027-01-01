//! Partija 2–4 igrača: svako sjedalo ima svoj `GameState`, a potez prelazi nakon upisa.

use crate::{
    Action, Column, Config, Error, FLAT_OBS_DIM, GameState, MULTI_FLAT_OBS_DIM, N_ACTIONS, N_CELLS,
    N_DICE, ObsDictMut, RewardMode, Row,
};

/// Gornja granica rezultata partije: 4 stupca × (105 + 30 + (30 − 5) · 5 + 352) = 4 × 612
const MAX_TOTAL: f32 = 2448.0;

/// Ishod jednog koraka partije više igrača.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct MultiStepOutcome {
    pub seat: u8,    // sjedalo koje je odigralo
    pub reward: i32, // dense nagrada tog sjedala
    pub done: bool,  // kraj cijele partije
    pub written: Option<(Column, Row, i16)>,
}

/// Odredišni bufferi opažanja za jedno sjedalo; alocira ih pozivatelj.
pub struct MultiObsDictMut<'a> {
    pub board: &'a mut [i16; N_CELLS],
    pub dice: &'a mut [u8; N_DICE],
    pub roll: &'a mut i8,
    pub announced: &'a mut i8,
    pub turn: &'a mut i16,
    pub totals: &'a mut [i16; 4], // rezultat po apsolutnom sjedalu, -1 za nepostojeća
    pub filled: &'a mut [i16; 4], // popunjena polja po apsolutnom sjedalu, -1 za nepostojeća
    pub seat: &'a mut i8,
    pub num_players: &'a mut i8,
}

/// Partija 2–4 igrača; svako sjedalo baca svoje kockice (`seeds[seat]`).
pub struct MultiGame {
    games: Vec<GameState>, // jedna ploča i generator po sjedalu
    current: u8,           // sjedalo na potezu
    n: u8,                 // broj igrača
}

impl MultiGame {
    /// Nova partija; svako sjedalo odmah ima 1. bacanje, na potezu je sjedalo 0.
    pub fn new(num_players: u8, seeds: &[u64], config: Config) -> Result<Self, Error> {
        if !(2..=4).contains(&num_players) {
            return Err(Error::InvalidConfig(format!(
                "num_players mora biti 2–4, dobiveno {num_players}"
            )));
        }
        if seeds.len() != num_players as usize {
            let broj_seedova = seeds.len();
            return Err(Error::InvalidConfig(format!(
                "broj seedova ({broj_seedova}) nije jednak broju igrača ({num_players})"
            )));
        }
        if config.reward_mode == RewardMode::Sparse {
            return Err(Error::InvalidConfig(
                "MultiGame podržava samo dense nagradu".to_string(),
            ));
        }

        // Svako sjedalo ima svoj seed, pa tuđe odluke ne mijenjaju njegove kockice.
        let mut games = Vec::with_capacity(seeds.len());
        for &seed in seeds {
            games.push(GameState::new(seed, config));
        }
        Ok(MultiGame {
            games,
            current: 0,
            n: num_players,
        })
    }

    /// Sjedalo na potezu.
    pub fn current_seat(&self) -> u8 {
        self.current
    }

    /// Akcija sjedala na potezu; nakon upisa potez prelazi na sljedeće sjedalo.
    pub fn step(&mut self, a: Action) -> Result<MultiStepOutcome, Error> {
        // Nevaljanu ili nedopuštenu akciju i kraj partije odbija sam GameState, prije ikakve
        // promjene. Nakon kraja su sva sjedala gotova, pa GameOver vraća bilo koje od njih.
        let seat = self.current;
        let ishod = self.games[seat as usize].step(a)?;

        // Ponovno bacanje i najava ne mijenjaju sjedalo; nakon zadnjeg opet igra sjedalo 0.
        if ishod.written.is_some() {
            self.current = (self.current + 1) % self.n;
        }

        Ok(MultiStepOutcome {
            seat,
            reward: ishod.reward,
            done: self.is_over(),
            written: ishod.written,
        })
    }

    /// Maska sjedala na potezu; nakon kraja sve `false`.
    pub fn legal_mask(&self) -> [bool; N_ACTIONS] {
        // Nakon kraja su sva sjedala gotova, pa GameState sam vraća praznu masku.
        self.games[self.current as usize].legal_mask()
    }

    /// Rezultat po sjedalu, `-1` za nepostojeća.
    pub fn totals(&self) -> [i32; 4] {
        let mut rezultati = [-1; 4];
        for (i, game) in self.games.iter().enumerate() {
            rezultati[i] = game.total();
        }
        rezultati
    }

    /// Rang po sjedalu nakon kraja (1 = pobjednik, izjednačeni dijele rang); inače `None`.
    pub fn ranks(&self) -> Option<[u8; 4]> {
        if !self.is_over() {
            return None;
        }

        let rezultati = self.totals();
        let mut rangovi = [0; 4];
        for i in 0..self.games.len() {
            let mut rang = 1;
            // Nepostojeća sjedala imaju -1, pa nikad nisu bolja od stvarnog rezultata.
            for drugi in rezultati {
                if drugi > rezultati[i] {
                    rang += 1;
                }
            }
            rangovi[i] = rang;
        }
        Some(rangovi)
    }

    /// Kraj partije: sva sjedala su popunila 56 polja.
    pub fn is_over(&self) -> bool {
        for game in &self.games {
            if !game.is_over() {
                return false;
            }
        }
        true
    }

    /// Ploča sjedala `seat` (`-1` = prazno polje).
    pub fn board(&self, seat: u8) -> &[[i16; 14]; 4] {
        self.games[seat as usize].board()
    }

    /// Opažanje sjedala `seat` u buffere pozivatelja, bez alokacije.
    pub fn write_obs_dict(&self, seat: u8, out: MultiObsDictMut<'_>) {
        self.games[seat as usize].write_obs_dict(ObsDictMut {
            board: out.board,
            dice: out.dice,
            roll: out.roll,
            announced: out.announced,
            turn: out.turn,
        });

        // Tuđe ploče agent ne vidi, samo rezultat i broj popunjenih polja (D50).
        out.totals.fill(-1);
        out.filled.fill(-1);
        for (i, game) in self.games.iter().enumerate() {
            // Rezultat je najviše 2448, pa stane u i16.
            out.totals[i] = game.total() as i16;
            out.filled[i] = game.filled() as i16;
        }

        *out.seat = seat as i8;
        *out.num_players = self.n as i8;
    }

    /// Opažanje sjedala `seat` kao vektor od `MULTI_FLAT_OBS_DIM` (174) brojeva u [0, 1].
    ///
    /// # Panics
    /// Ako `out.len() != MULTI_FLAT_OBS_DIM`.
    pub fn write_obs_flat(&self, seat: u8, out: &mut [f32]) {
        assert_eq!(out.len(), MULTI_FLAT_OBS_DIM);
        out.fill(0.0);

        // Prvih 164 znači isto kao kod jednog igrača.
        let ja = &self.games[seat as usize];
        ja.write_obs_flat(&mut out[..FLAT_OBS_DIM]);
        out[FLAT_OBS_DIM] = ja.total() as f32 / MAX_TOTAL;

        // Protivnici redom kojim igraju nakon mene, po tri broja; nepostojeći ostaju nule.
        for k in 0..self.n - 1 {
            let sjedalo = (seat + 1 + k) % self.n;
            let protivnik = &self.games[sjedalo as usize];
            let pocetak = FLAT_OBS_DIM + 1 + 3 * k as usize;
            out[pocetak] = 1.0;
            out[pocetak + 1] = protivnik.total() as f32 / MAX_TOTAL;
            out[pocetak + 2] = protivnik.filled() as f32 / N_CELLS as f32;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::testing::state_from;

    /// Gotova partija u kojoj svako sjedalo ima zadani rezultat (jedno polje, ostalo nule).
    fn gotova(rezultati: &[i16]) -> MultiGame {
        let mut games = Vec::new();
        for &rezultat in rezultati {
            let mut board = [[0; 14]; 4];
            board[Column::Free as usize][Row::Yamb as usize] = rezultat;
            games.push(state_from(1, Config::default(), board, [1; 5], 1, None));
        }
        MultiGame {
            games,
            current: 0,
            n: rezultati.len() as u8,
        }
    }

    fn poruka(n: u8, seeds: &[u64], config: Config) -> String {
        match MultiGame::new(n, seeds, config) {
            Err(Error::InvalidConfig(poruka)) => poruka,
            _ => panic!("očekivana je greška InvalidConfig"),
        }
    }

    #[test]
    fn neispravne_postavke() {
        let config = Config::default();
        assert_eq!(
            poruka(1, &[1], config),
            "num_players mora biti 2–4, dobiveno 1"
        );
        assert_eq!(
            poruka(5, &[1; 5], config),
            "num_players mora biti 2–4, dobiveno 5"
        );
        assert_eq!(
            poruka(2, &[1, 2, 3], config),
            "broj seedova (3) nije jednak broju igrača (2)"
        );
        let sparse = Config {
            reward_mode: RewardMode::Sparse,
            ..config
        };
        assert_eq!(
            poruka(2, &[1, 2], sparse),
            "MultiGame podržava samo dense nagradu"
        );
    }

    #[test]
    fn greska_ne_mijenja_stanje() {
        let mut game = MultiGame::new(2, &[1, 2], Config::default()).unwrap();
        game.step(Action(64)).unwrap(); // upis, na potezu je sjedalo 1
        let prije = game.games.clone();
        assert_eq!(game.step(Action(102)), Err(Error::InvalidAction(102)));
        assert_eq!(game.step(Action(0)), Err(Error::IllegalAction(0)));
        assert_eq!(game.games, prije);
        assert_eq!(game.current_seat(), 1);

        let mut kraj = gotova(&[50, 80]);
        let prije = kraj.games.clone();
        assert_eq!(kraj.legal_mask(), [false; N_ACTIONS]);
        assert_eq!(kraj.step(Action(1)), Err(Error::GameOver));
        assert_eq!(kraj.games, prije);
    }

    #[test]
    fn izjednaceni_dijele_rang() {
        assert_eq!(gotova(&[50, 80]).ranks(), Some([2, 1, 0, 0]));
        assert_eq!(gotova(&[70, 65, 70]).ranks(), Some([1, 3, 1, 0]));
        assert_eq!(gotova(&[50, 62, 50, 48]).ranks(), Some([2, 1, 2, 4]));
        // Rezultat 0 je i dalje postojeće sjedalo.
        assert_eq!(gotova(&[0, 0]).ranks(), Some([1, 1, 0, 0]));
    }

    #[test]
    fn protivnici_su_redom_iza_sjedala() {
        let game = gotova(&[50, 60, 70, 80]);
        let mut out = [0.0; MULTI_FLAT_OBS_DIM];
        game.write_obs_flat(2, &mut out);
        let bodovi = [out[164], out[166], out[169], out[172]];
        assert_eq!(
            bodovi.map(|v| (v * MAX_TOTAL).round() as i32),
            [70, 80, 50, 60]
        );
    }

    #[test]
    #[should_panic]
    fn kriva_duljina_opazanja() {
        let game = MultiGame::new(2, &[1, 2], Config::default()).unwrap();
        game.write_obs_flat(0, &mut [0.0; FLAT_OBS_DIM]);
    }
}
