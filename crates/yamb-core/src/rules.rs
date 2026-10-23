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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::testing::state_from;
    use crate::types::{Config, Row};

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
    fn za_vrijeme_najave_samo_najavljeno_polje() {
        let s = state_from(
            42,
            Config::default(),
            [[-1; 14]; 4],
            [1, 2, 3, 4, 5],
            1,
            Some(Row::Ones),
        );
        let m = legal_mask(&s);

        // jedini upis je WRITE(najava, jedinice) = 74, nema druge najave
        for (i, &b) in m.iter().enumerate().skip(32) {
            assert_eq!(b, i == 74, "indeks {i}");
        }
        assert!(m[1..=31].iter().all(|&b| b));
    }

    #[test]
    fn nakon_najave_u_trecem_bacanju_samo_upis() {
        let s = state_from(
            42,
            Config::default(),
            [[-1; 14]; 4],
            [1, 2, 3, 4, 5],
            3,
            Some(Row::Yamb),
        );
        let m = legal_mask(&s);

        for (i, &b) in m.iter().enumerate() {
            assert_eq!(b, i == 87, "indeks {i}");
        }
    }

    #[test]
    fn najava_samo_nakon_prvog_bacanja() {
        let prvo = mask_for([[-1; 14]; 4]);
        assert!(prvo[88..=101].iter().all(|&b| b));

        for roll in [2, 3] {
            let s = state_from(
                42,
                Config::default(),
                [[-1; 14]; 4],
                [1, 2, 3, 4, 5],
                roll,
                None,
            );
            let m = legal_mask(&s);
            assert!(m[88..=101].iter().all(|&b| !b), "roll {roll}");
        }
    }

    #[test]
    fn najava_samo_praznih_polja() {
        let mut board = [[-1; 14]; 4];
        board[3][Row::Straight as usize] = 45;
        let m = mask_for(board);

        for (i, &b) in m.iter().enumerate().skip(88) {
            assert_eq!(b, i != 88 + Row::Straight as usize, "indeks {i}");
        }
    }

    /// dolje, gore i slobodna puni, u najavi prazni samo tris i yamb
    fn ploca_za_prisilnu() -> [[i16; 14]; 4] {
        let mut board = [[0; 14]; 4];
        board[3][Row::Trips as usize] = -1;
        board[3][Row::Yamb as usize] = -1;
        board
    }

    #[test]
    fn prisilna_najava_samo_announce() {
        let m = mask_for(ploca_za_prisilnu());

        // 88 + tris = 97, 88 + yamb = 101; REROLL i svi upisi zabranjeni
        for (i, &b) in m.iter().enumerate() {
            assert_eq!(b, i == 97 || i == 101, "indeks {i}");
        }
    }

    #[test]
    fn nakon_prisilne_najave_reroll_dopusten() {
        let s = state_from(
            42,
            Config::default(),
            ploca_za_prisilnu(),
            [1, 2, 3, 4, 5],
            1,
            Some(Row::Trips),
        );
        let m = legal_mask(&s);

        // REROLL 1–31 i WRITE(najava, tris) = 74 + 9
        for (i, &b) in m.iter().enumerate() {
            assert_eq!(b, (1..=31).contains(&i) || i == 83, "indeks {i}");
        }
    }

    #[test]
    fn nije_prisilna_dok_ima_mjesta_izvan_najave() {
        let mut board = ploca_za_prisilnu();
        board[2][Row::Max as usize] = -1;
        let m = mask_for(board);

        assert!(m[1..=31].iter().all(|&b| b));
        assert!(m[66]);
        assert!(m[97] && m[101]);
    }
}
