//! Dopušteni potezi

use crate::GameState;
use crate::types::{N_ACTIONS, N_ROWS};

pub(crate) fn legal_mask(state: &GameState) -> [bool; N_ACTIONS] {
    let mut mask = [false; N_ACTIONS];
    // P6, P8 ponovno bacanje nepraznog podskupa, najviše 3 bacanja
    if state.roll < 3 {
        mask[1..=31].fill(true);
    }

    // P18 nakon najave smije se upisati samo najavljeno polje
    if state.announced.is_some() {
        return mask;
    }

    let board = &state.board;

    // P11 ↓ prvo prazno polje odozgo
    if let Some(r) = board[0].iter().position(|&v| v == -1) {
        mask[32 + r] = true;
    }
    // P12 ↑ prvo prazno polje odozdo
    if let Some(r) = board[1].iter().rposition(|&v| v == -1) {
        mask[32 + 14 + r] = true;
    }

    // P13 slobodna: bilo koje prazno polje
    // P14 najava (74–87) i ANNOUNCE (88–101) ostaju false do CORE-04
    for r in 0..N_ROWS {
        if board[2][r] == -1 {
            mask[32 + 2 * 14 + r] = true;
        }
    }

    mask
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::testing::state_from;
    use crate::types::Config;

    fn mask_for(board: [[i16; 14]; 4]) -> [bool; N_ACTIONS] {
        let s = state_from(42, Config::default(), board, [1, 2, 3, 4, 5], 1, None);
        legal_mask(&s)
    }

    #[test]
    fn prazna_ploca_47_dopustenih() {
        let s = GameState::new(42, Config::default());
        let m = legal_mask(&s);

        assert!(!m[0]);
        assert_eq!(m[..88].iter().filter(|&&b| b).count(), 47);
    }

    #[test]
    fn dolje_s_13_popunjenih_samo_45() {
        let mut board = [[-1; 14]; 4];
        board[0][..13].fill(0);
        let m = mask_for(board);

        for (i, &b) in m.iter().enumerate().take(46).skip(32) {
            assert_eq!(b, i == 45, "indeks {i}");
        }
    }

    #[test]
    fn pun_dolje_nista_u_dolje() {
        let mut board = [[-1; 14]; 4];
        board[0] = [0; 14];
        let m = mask_for(board);

        assert!(m[32..=45].iter().all(|&b| !b));
    }

    #[test]
    fn za_vrijeme_najave_nema_upisa() {
        let s = state_from(
            42,
            Config::default(),
            [[-1; 14]; 4],
            [1, 2, 3, 4, 5],
            1,
            Some(crate::types::Row::Ones),
        );
        let m = legal_mask(&s);

        assert!(m[32..=87].iter().all(|&b| !b));
        assert!(m[1..=31].iter().all(|&b| b));
    }
}
