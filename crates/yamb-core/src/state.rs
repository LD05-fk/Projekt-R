//! Stanje jedne partije

use rand_pcg::Pcg64Mcg;

use crate::dice;
use crate::rng::new_rng;
use crate::types::{Config, Row};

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
}
