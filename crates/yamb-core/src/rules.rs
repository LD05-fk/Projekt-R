//! Dopušteni potezi

use crate::GameState;
use crate::types::{N_ACTIONS, N_ROWS};

pub(crate) fn legal_mask(state: &GameState) -> [bool; N_ACTIONS] {
    let mut mask = [false; N_ACTIONS];
    let board = &state.board;

    // P21 prisilna najava: dolje, gore i slobodna su puni, a najave još nema
    let prazno_polje = &-1;
    let dolje_pun = !board[0].contains(prazno_polje);
    let gore_pun = !board[1].contains(prazno_polje);
    let slobodna_puna = !board[2].contains(prazno_polje);
    let nema_najave = state.announced.is_none();

    let forced = nema_najave && dolje_pun && gore_pun && slobodna_puna;

    // P6, P8 ponovno bacanje nepraznog podskupa, najviše 3 bacanja; ne dok se mora najaviti
    if state.roll < 3 && !forced {
        mask[1..=31].fill(true);
    }

    // P18 nakon najave smije se upisati samo najavljeno polje
    if let Some(r) = state.announced {
        mask[32 + 3 * 14 + r as usize] = true;
        return mask;
    }

    // P16, P17 najava samo nakon 1. bacanja, bilo koje prazno polje najave
    if state.roll == 1 {
        for r in 0..N_ROWS {
            if board[3][r] == -1 {
                mask[88 + r] = true;
            }
        }
    }

    // P11 dolje: prvo prazno polje odozgo
    if let Some(r) = board[0].iter().position(|&v| v == -1) {
        mask[32 + r] = true;
    }
    // P12 gore: prvo prazno polje odozdo
    if let Some(r) = board[1].iter().rposition(|&v| v == -1) {
        mask[32 + 14 + r] = true;
    }

    // P13 slobodna: bilo koje prazno polje
    for r in 0..N_ROWS {
        if board[2][r] == -1 {
            mask[32 + 2 * 14 + r] = true;
        }
    }

    mask
}
