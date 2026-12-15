//! Jednostavni botovi

use crate::{Action, Column, GameState, N_ACTIONS, N_ROWS, Row, scoring};
use rand::{Rng, RngExt};
use std::cmp::Reverse;

/// Jednoliko nasumična dopuštena akcija; troši točno jedno izvlačenje iz `rng`.
pub fn random_action(mask: &[bool; N_ACTIONS], rng: &mut impl Rng) -> Action {
    let mut k = 0;
    for &el in mask.iter() {
        if el {
            k += 1;
        }
    }

    if k == 0 {
        panic!("random_action: nema dopuštenih akcija");
    }

    let j = rng.random_range(0..k);
    let mut count = 0;
    for (i, &el) in mask.iter().enumerate() {
        if el {
            if count == j {
                return Action(i as u8);
            }
            count += 1;
        }
    }
    unreachable!()
}

/// Razlika zbroja stupca nakon upisa, bez izmjene stanja igre.
fn write_reward(state: &GameState, col: usize, row: usize) -> i32 {
    let mut stupac = state.board[col];
    let prije = scoring::column_totals(&stupac).total;
    stupac[row] = scoring::score(Row::ALL[row], &state.dice);
    scoring::column_totals(&stupac).total - prije
}

/// Bira dopušteni upis s najvećom trenutnom nagradom ili najbolju prisilnu najavu.
/// Kod izjednačenja bira manji indeks akcije. Partija mora biti u tijeku.
pub fn greedy_action(state: &GameState) -> Action {
    const WRITE_START: usize = 32;
    const ANNOUNCE_START: usize = 88;
    let maska = state.legal_mask();
    let upisi = &maska[WRITE_START..ANNOUNCE_START];
    let (pocetak, kandidati) = if upisi.contains(&true) {
        (WRITE_START, upisi)
    } else {
        (ANNOUNCE_START, &maska[ANNOUNCE_START..])
    };

    let indeks = kandidati
        .iter()
        .enumerate()
        .filter_map(|(i, &dopusten)| dopusten.then_some(i))
        .max_by_key(|&i| {
            let stupac = if pocetak == WRITE_START {
                i / N_ROWS
            } else {
                Column::Announce as usize
            };
            (write_reward(state, stupac, i % N_ROWS), Reverse(i))
        })
        .expect("greedy_action: nema dopuštenih upisa ni najava");
    Action((pocetak + indeks) as u8)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Config;
    use crate::rng::new_rng;
    use crate::testing::state_from;

    #[test]
    fn jedina_dopustena_akcija_uvijek_vraca_nju() {
        let mut mask = [false; N_ACTIONS];
        mask[97] = true;
        let mut rng = new_rng(1);
        for _ in 0..100 {
            assert_eq!(random_action(&mask, &mut rng), Action(97));
        }
    }

    #[test]
    #[should_panic(expected = "random_action: nema dopuštenih akcija")]
    fn prazna_maska_izaziva_panic() {
        random_action(&[false; N_ACTIONS], &mut new_rng(1));
    }

    #[test]
    fn greedy_bira_manji_indeks_kod_izjednacenja() {
        let state = state_from(42, Config::default(), [[-1; 14]; 4], [6; 5], 1, None);
        // Yamb u stupcima gore i slobodno vrijedi 90. Dostupne su i dobrovoljne najave.
        assert_eq!(greedy_action(&state), Action(59));
    }

    #[test]
    fn nagrada_ukljucuje_samo_novootkljucane_zbrojeve() {
        let mut board = [[-1; 14]; 4];
        board[0][..6].copy_from_slice(&[3, 8, 12, 16, 15, -1]);
        board[2][Row::Ones as usize] = 2;
        board[2][Row::Max as usize] = 27;
        let state = state_from(42, Config::default(), board, [1, 2, 6, 6, 6], 1, None);

        assert_eq!(write_reward(&state, 0, Row::Sixes as usize), 18 + 30);
        assert_eq!(write_reward(&state, 2, Row::Min as usize), (27 - 21) * 2);
        assert_eq!(write_reward(&state, 3, Row::Min as usize), 0);
        assert_eq!(greedy_action(&state), Action(37));
    }

    #[test]
    fn prisilna_najava_bira_najvrjedniji_redak_pa_ga_upisuje() {
        let mut board = [[0; 14]; 4];
        board[3] = [-1; 14];
        let mut state = state_from(42, Config::default(), board, [6; 5], 1, None);

        let akcija = greedy_action(&state);
        assert_eq!(akcija, Action(101));
        state.step(akcija).unwrap();
        assert_eq!(greedy_action(&state), Action(87));
    }

    #[test]
    fn greedy_zavrsava_partiju_bez_ponovnog_bacanja() {
        let mut state = GameState::new(42, Config::default());
        while !state.is_over() {
            let akcija = greedy_action(&state);
            assert!(akcija.0 >= 32);
            state.step(akcija).unwrap();
        }
        assert_eq!(state.filled(), 56);
    }
}
