//! Pomoć za testove: izrada proizvoljnih stanja igre.

use crate::state::GameState;
use crate::types::{Config, Row};

/// Najveći bodovi po retku, za integracijske testove (`tests/scoring.rs`).
pub const MAX_SCORE: [i16; 14] = crate::scoring::MAX_SCORE;

pub fn state_from(
    seed: u64,
    config: Config,
    board: [[i16; 14]; 4],
    dice: [u8; 5],
    roll: u8,
    announced: Option<Row>,
) -> GameState {
    let mut s = GameState::new(seed, config);
    s.board = board;
    s.dice = dice;
    s.slozi_ako_treba();
    s.roll = roll;
    s.announced = announced;
    let mut filled = 0;
    for col in &board {
        for &v in col {
            if v != -1 {
                filled += 1;
            }
        }
    }
    s.filled = filled;

    for (i, col) in board.iter().enumerate() {
        let mut upper = 0;
        for &v in &col[0..6] {
            if v != -1 {
                upper += v;
            }
        }
        s.upper_bonus_paid[i] = upper >= 60;

        let ones = col[Row::Ones as usize];
        let max = col[Row::Max as usize];
        let min = col[Row::Min as usize];
        s.middle_paid[i] = ones != -1 && max != -1 && min != -1;
    }
    s
}

/// Postavi kockice (složene ako je `sort_dice` uključen, kao i nakon svakog bacanja)
pub fn set_dice(state: &mut GameState, dice: [u8; 5]) {
    state.dice = dice;
    state.slozi_ako_treba();
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn state_from_racuna_polja() {
        let mut board = [[-1; 14]; 4];
        // stupac 0: tri od svakog broja 1–6 → 3+6+9+12+15+18 = 63 (≥ 60 → bonus)
        board[0][0..6].copy_from_slice(&[3, 6, 9, 12, 15, 18]);
        // stupac 1: jedinice, max i min upisani
        board[1][Row::Ones as usize] = 3;
        board[1][Row::Max as usize] = 28;
        board[1][Row::Min as usize] = 8;

        let s = state_from(
            1,
            Config::default(),
            board,
            [6, 5, 4, 3, 2],
            2,
            Some(Row::Yamb),
        );

        assert_eq!(s.filled(), 9);
        assert_eq!(s.upper_bonus_paid, [true, false, false, false]);
        assert_eq!(s.middle_paid, [false, true, false, false]);
        assert_eq!(s.dice_view(), [2, 3, 4, 5, 6]);
        assert_eq!(s.roll(), 2);
        assert_eq!(s.announced(), Some(Row::Yamb));
    }

    #[test]
    fn set_dice_postavlja_kockice() {
        let mut s = GameState::new(1, Config::default());
        set_dice(&mut s, [1, 1, 1, 1, 1]);
        assert_eq!(s.dice_view(), [1, 1, 1, 1, 1]);
    }
}
