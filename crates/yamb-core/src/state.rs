//! Stanje jedne partije

use rand_pcg::Pcg64Mcg;

use crate::rng::new_rng;
use crate::scoring::ColumnTotals;
use crate::types::{Config, Row};
use crate::{Action, ActionKind, Error, N_ACTIONS, RewardMode, StepOutcome, dice, rules, scoring};

#[derive(Clone, Debug, PartialEq)]
pub struct GameState {
    pub(crate) board: [[i16; 14]; 4],
    pub(crate) dice: [u8; 5],
    pub(crate) roll: u8,
    pub(crate) announced: Option<Row>,
    pub(crate) filled: u8,
    pub(crate) upper_bonus_paid: [bool; 4],
    pub(crate) middle_paid: [bool; 4],
    pub(crate) rng: Pcg64Mcg,
    pub(crate) seed: u64,
    pub(crate) config: Config,
}

impl GameState {
    pub fn new(seed: u64, config: Config) -> Self {
        let mut state = GameState {
            board: [[-1; 14]; 4],
            dice: [0; 5],
            roll: 1,
            announced: None,
            filled: 0,
            upper_bonus_paid: [false; 4],
            middle_paid: [false; 4],
            rng: new_rng(seed),
            seed,
            config,
        };
        dice::roll_all(&mut state.dice, &mut state.rng);
        state.slozi_ako_treba();
        state
    }

    pub fn legal_mask(&self) -> [bool; N_ACTIONS] {
        if self.is_over() {
            return [false; N_ACTIONS];
        }
        rules::legal_mask(self)
    }

    pub fn column_totals(&self) -> [ColumnTotals; 4] {
        self.board.map(|col| scoring::column_totals(&col))
    }

    pub fn total(&self) -> i32 {
        let mut rezultat = 0;
        for column in self.column_totals() {
            rezultat += column.total;
        }
        rezultat
    }

    /// D23 kod `sort_dice` kockice se u stanju čuvaju složene, pa bit i REROLL maske
    /// odgovara i-toj kockici prikaza bez ikakvog preslikavanja
    pub(crate) fn slozi_ako_treba(&mut self) {
        if self.config.sort_dice {
            self.dice = dice::sorted(self.dice);
        }
    }

    pub fn step(&mut self, action: Action) -> Result<StepOutcome, Error> {
        if action.0 > 101 {
            return Err(Error::InvalidAction(action.0));
        }
        if self.is_over() {
            return Err(Error::GameOver);
        }
        if !self.legal_mask()[action.0 as usize] {
            return Err(Error::IllegalAction(action.0));
        }

        let kind = Action::decode(action.0).expect("akcija je provjerena");

        match kind {
            ActionKind::Reroll { mask } => {
                dice::reroll(&mut self.dice, mask, &mut self.rng);
                self.slozi_ako_treba();
                self.roll += 1;
                Ok(StepOutcome {
                    reward: 0,
                    done: false,
                    written: None,
                })
            }

            ActionKind::Write { col, row } => {
                let c = col as usize;
                let s = scoring::score(row, &self.dice);
                self.board[c][row as usize] = s;
                self.filled += 1;

                // P36, P38 max i min sami ne ulaze u rezultat, vrijede samo kroz srednji dio
                let mut reward = if row == Row::Max || row == Row::Min {
                    0
                } else {
                    s as i32
                };

                let ct = scoring::column_totals(&self.board[c]);
                if !self.upper_bonus_paid[c] && ct.upper >= 60 {
                    reward += 30;
                    self.upper_bonus_paid[c] = true;
                }

                let col_ref = &self.board[c];
                if !self.middle_paid[c]
                    && col_ref[Row::Ones as usize] != -1
                    && col_ref[Row::Max as usize] != -1
                    && col_ref[Row::Min as usize] != -1
                {
                    reward += ct.middle;
                    self.middle_paid[c] = true;
                }

                let done = self.is_over();
                if !done {
                    self.roll = 1;
                    self.announced = None;
                    dice::roll_all(&mut self.dice, &mut self.rng);
                    self.slozi_ako_treba();
                }

                let vracena = match self.config.reward_mode {
                    RewardMode::Dense => reward,
                    RewardMode::Sparse => {
                        if done {
                            self.total()
                        } else {
                            0
                        }
                    }
                };

                Ok(StepOutcome {
                    reward: vracena,
                    done,
                    written: Some((col, row, s)),
                })
            }

            ActionKind::Announce { row } => {
                self.announced = Some(row);
                Ok(StepOutcome {
                    reward: 0,
                    done: false,
                    written: None,
                })
            }
        }
    }

    pub fn dice_view(&self) -> [u8; 5] {
        self.dice
    }

    pub fn board(&self) -> &[[i16; 14]; 4] {
        &self.board
    }

    pub fn roll(&self) -> u8 {
        self.roll
    }

    pub fn announced(&self) -> Option<Row> {
        self.announced
    }

    pub fn filled(&self) -> u8 {
        self.filled
    }

    pub fn is_over(&self) -> bool {
        self.filled == 56
    }

    pub fn seed(&self) -> u64 {
        self.seed
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::testing::{set_dice, state_from};
    use crate::types::Column;

    fn sparse() -> Config {
        Config {
            reward_mode: RewardMode::Sparse,
            ..Config::default()
        }
    }

    /// Ploča puna nula osim slobodnog yamba (`step(73)` je zadnji upis partije)
    fn ploca_bez_zadnjeg() -> [[i16; 14]; 4] {
        let mut board = [[0; 14]; 4];
        board[Column::Free as usize][Row::Yamb as usize] = -1;
        board
    }

    #[test]
    fn vrste_gresaka() {
        let mut s = GameState::new(42, Config::default());
        assert_eq!(s.step(Action(102)), Err(Error::InvalidAction(102)));
        assert_eq!(s.step(Action(0)), Err(Error::IllegalAction(0)));
        // upis u najavu bez najave
        assert_eq!(s.step(Action(74)), Err(Error::IllegalAction(74)));

        let mut gotovo = state_from(42, Config::default(), [[0; 14]; 4], [1; 5], 1, None);
        assert!(gotovo.is_over());
        assert_eq!(gotovo.step(Action(1)), Err(Error::GameOver));
        // provjera raspona je prije provjere kraja partije
        assert_eq!(gotovo.step(Action(102)), Err(Error::InvalidAction(102)));
    }

    #[test]
    fn announce_mijenja_samo_announced() {
        let mut s = GameState::new(42, Config::default());
        let prije = s.clone();

        // 88 + tris
        let out = s.step(Action(97)).unwrap();

        assert_eq!(
            out,
            StepOutcome {
                reward: 0,
                done: false,
                written: None,
            }
        );
        // kockice, roll, ploča i generator isti kao u klonu, razlikuje se samo najava
        let mut ocekivano = prije;
        ocekivano.announced = Some(Row::Trips);
        assert_eq!(s, ocekivano);
    }

    #[test]
    fn srednji_dio_se_isplacuje_jednom() {
        let mut board = [[-1; 14]; 4];
        board[2][Row::Ones as usize] = 2;
        board[2][Row::Max as usize] = 27;
        let mut s = state_from(42, Config::default(), board, [1, 1, 2, 2, 3], 1, None);
        s.step(Action(67)).unwrap();

        // tris 32 u isti stupac: samo bodovi polja, srednji dio ne dolazi ponovno
        set_dice(&mut s, [4, 4, 4, 1, 2]);
        assert_eq!(s.step(Action(69)).unwrap().reward, 32);
    }

    #[test]
    fn zadnji_upis_zavrsava_partiju() {
        for (config, nagrada) in [(Config::default(), 90), (sparse(), 90)] {
            let mut s = state_from(42, config, ploca_bez_zadnjeg(), [6; 5], 1, None);
            let rng = s.rng.clone();

            // slobodni yamb 30 + 60; sve ostalo je 0, pa je total() isto 90
            let out = s.step(Action(73)).unwrap();

            assert_eq!(out.reward, nagrada);
            assert_eq!(out.reward, s.total());
            assert!(out.done);
            assert!(s.is_over());
            assert_eq!(s.filled(), 56);
            // nakon zadnjeg upisa nema novog bacanja
            assert_eq!(s.dice_view(), [6; 5]);
            assert_eq!(s.rng, rng);
        }
    }

    #[test]
    fn nakon_kraja_maska_prazna_i_game_over() {
        // zadnji upis je najavljeni yamb iz 1. bacanja
        let mut board = [[0; 14]; 4];
        board[Column::Announce as usize][Row::Yamb as usize] = -1;
        let mut s = state_from(42, Config::default(), board, [6; 5], 1, Some(Row::Yamb));
        s.step(Action(87)).unwrap();

        // roll i najava su ostali, a maska svejedno ne dopušta ni REROLL ni upis
        assert_eq!(s.roll(), 1);
        assert_eq!(s.announced(), Some(Row::Yamb));
        assert_eq!(s.legal_mask(), [false; N_ACTIONS]);
        let prije = s.clone();
        assert_eq!(s.step(Action(1)), Err(Error::GameOver));
        assert_eq!(s, prije);
    }

    #[test]
    fn sort_dice_isti_multiskup_kao_neslozeno() {
        // ponovno bacanje k kockica troši k brojeva, pa iste akcije nad istim kockicama
        // daju iste kockice; slaganje mijenja samo njihov redoslijed
        let neslozeno = Config {
            sort_dice: false,
            ..Config::default()
        };
        for seed in 0..100 {
            let mut a = GameState::new(seed, Config::default());
            let mut b = GameState::new(seed, neslozeno);
            // baci najmanju kockicu u složenom prikazu, odnosno istu kockicu u nesloženom
            let najmanja = (0..5).min_by_key(|&i| b.dice[i]).unwrap();
            a.step(Action(1)).unwrap();
            b.step(Action(1 << najmanja)).unwrap();

            assert_eq!(a.dice_view(), dice::sorted(b.dice_view()), "seed {seed}");
        }
    }
}
