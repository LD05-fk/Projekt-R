//! Stanje jedne partije

use rand_pcg::Pcg64Mcg;

use crate::rng::new_rng;
use crate::types::{Config, Row};
use crate::{Action, ActionKind, Error, N_ACTIONS, StepOutcome, dice, rules, scoring};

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
        state
    }

    pub fn legal_mask(&self) -> [bool; N_ACTIONS] {
        rules::legal_mask(self)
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
                self.roll += 1;
                Ok(StepOutcome {
                    reward: 0,
                    done: false,
                    written: None,
                })
            }

            ActionKind::Write { col, row } => {
                let s = scoring::score(row, &self.dice);
                self.board[col as usize][row as usize] = s;
                self.filled += 1;

                self.roll = 1;
                self.announced = None;
                dice::roll_all(&mut self.dice, &mut self.rng);
                Ok(StepOutcome {
                    reward: s as i32,
                    done: false,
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
        if self.config.sort_dice {
            dice::sorted(self.dice)
        } else {
            self.dice
        }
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
    use crate::testing::state_from;
    use crate::types::Column;

    #[test]
    fn nova_partija() {
        let s = GameState::new(42, Config::default());

        assert_eq!(s.roll(), 1);
        assert_eq!(s.filled(), 0);
        assert_eq!(s.announced(), None);
        assert!(!s.is_over());
        assert_eq!(s.seed(), 42);
        assert_eq!(s.board(), &[[-1; 14]; 4]);
        for d in s.dice_view() {
            assert!((1..=6).contains(&d));
        }
    }

    #[test]
    fn isti_seed_iste_kockice() {
        let a = GameState::new(7, Config::default());
        let b = GameState::new(7, Config::default());

        assert_eq!(a, b);
    }

    #[test]
    fn sort_dice_samo_slaze_kockice() {
        let slozeno = GameState::new(7, Config::default());
        let neslozeno = GameState::new(
            7,
            Config {
                sort_dice: false,
                ..Config::default()
            },
        );

        assert_eq!(slozeno.dice_view(), dice::sorted(neslozeno.dice_view()));
    }

    #[test]
    fn greska_ne_mijenja_stanje() {
        let mut s = GameState::new(42, Config::default());

        for a in [0, 33, 74, 102] {
            let before = s.clone();
            assert!(s.step(Action(a)).is_err(), "akcija {a}");
            assert_eq!(s, before, "akcija {a}");
        }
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
    fn reroll_baca_odabrane_i_povecava_roll() {
        let mut s = state_from(
            42,
            Config::default(),
            [[-1; 14]; 4],
            [1, 2, 3, 4, 5],
            1,
            None,
        );

        let out = s.step(Action(0b00001)).unwrap();

        assert_eq!(
            out,
            StepOutcome {
                reward: 0,
                done: false,
                written: None,
            }
        );
        assert_eq!(s.roll(), 2);
        assert_eq!(s.dice[1..], [2, 3, 4, 5]);
        assert_eq!(s.filled(), 0);
    }

    #[test]
    fn nakon_treceg_bacanja_nema_rerolla() {
        let mut s = GameState::new(42, Config::default());
        s.step(Action(31)).unwrap();
        s.step(Action(31)).unwrap();

        assert_eq!(s.roll(), 3);
        assert_eq!(s.step(Action(31)), Err(Error::IllegalAction(31)));
    }

    #[test]
    fn write_upisuje_i_pocinje_novi_potez() {
        let mut s = state_from(42, Config::default(), [[-1; 14]; 4], [5; 5], 2, None);
        // slobodni stupac, petice: 32 + 2·14 + 4
        let out = s.step(Action(64)).unwrap();

        assert_eq!(
            out,
            StepOutcome {
                reward: 25,
                done: false,
                written: Some((Column::Free, Row::Fives, 25)),
            }
        );
        assert_eq!(s.board()[2][4], 25);
        assert_eq!(s.filled(), 1);
        assert_eq!(s.roll(), 1);
        assert_eq!(s.announced(), None);
        assert!(!s.legal_mask()[64]);
    }

    #[test]
    fn write_trosi_generator_za_novo_bacanje() {
        let mut s = state_from(42, Config::default(), [[-1; 14]; 4], [5; 5], 1, None);
        let mut rng = s.rng.clone();
        let mut ocekivano = [0; 5];
        dice::roll_all(&mut ocekivano, &mut rng);

        s.step(Action(64)).unwrap();

        assert_eq!(s.dice, ocekivano);
        assert_eq!(s.rng, rng);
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
    fn nedopustene_najave() {
        // druga najava u istom potezu
        let mut s = GameState::new(42, Config::default());
        s.step(Action(97)).unwrap();
        let prije = s.clone();
        assert_eq!(s.step(Action(88)), Err(Error::IllegalAction(88)));
        assert_eq!(s, prije);

        // najava nakon 2. bacanja
        let mut s = GameState::new(42, Config::default());
        s.step(Action(31)).unwrap();
        assert_eq!(s.step(Action(88)), Err(Error::IllegalAction(88)));

        // najava popunjenog polja
        let mut board = [[-1; 14]; 4];
        board[3][Row::Ones as usize] = 3;
        let mut s = state_from(42, Config::default(), board, [1; 5], 1, None);
        assert_eq!(s.step(Action(88)), Err(Error::IllegalAction(88)));
    }

    #[test]
    fn najava_reroll_i_upis_najavljenog() {
        let mut s = state_from(
            42,
            Config::default(),
            [[-1; 14]; 4],
            [5, 5, 5, 2, 1],
            1,
            None,
        );

        s.step(Action(97)).unwrap();
        s.step(Action(0b11000)).unwrap();
        assert_eq!(s.roll(), 2);
        assert_eq!(s.announced(), Some(Row::Trips));

        // tri petice ostaju: 3·5 + 20 = 35
        let out = s.step(Action(83)).unwrap();

        assert_eq!(out.reward, 35);
        assert_eq!(out.written, Some((Column::Announce, Row::Trips, 35)));
        assert_eq!(s.board()[3][Row::Trips as usize], 35);
        assert_eq!(s.roll(), 1);
        assert_eq!(s.announced(), None);
    }

    #[test]
    fn neispunjena_najava_upisuje_0() {
        // P19: najavljen yamb, a kockice nisu yamb
        let mut s = state_from(
            42,
            Config::default(),
            [[-1; 14]; 4],
            [1, 2, 3, 4, 6],
            1,
            Some(Row::Yamb),
        );

        let out = s.step(Action(87)).unwrap();

        assert_eq!(out.reward, 0);
        assert_eq!(out.written, Some((Column::Announce, Row::Yamb, 0)));
        assert_eq!(s.announced(), None);
    }
}
