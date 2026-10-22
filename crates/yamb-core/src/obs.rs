//! Pisači opažanja
use crate::scoring::MAX_SCORE;
use crate::{FLAT_OBS_DIM, GameState, N_CELLS, N_COLS, N_DICE, N_ROWS, scoring};

/// Najveći mogući gornji zbroj stupca (5+10+15+20+25+30)
const MAX_UPPER: f32 = 105.0;

/// Broj strana kockice
const DICE_FACES: usize = 6;

/// Najveći broj bacanja u potezu
const MAX_ROLLS: usize = 3;

// Raspored ravnog vektora opažanja; svaki blok počinje gdje prethodni završava
/// Zastavice popunjenosti polja (56)
const OBS_FILLED: usize = 0;
/// Normalizirani upisani rezultati polja (56)
const OBS_SCORES: usize = OBS_FILLED + N_CELLS; // = 56
/// One-hot vrijednosti kockica, 5 × 6 (30)
const OBS_DICE: usize = OBS_SCORES + N_CELLS; // = 112
/// One-hot trenutnog bacanja (3)
const OBS_ROLL: usize = OBS_DICE + N_DICE * DICE_FACES; // = 142
/// One-hot najavljenog reda (14)
const OBS_ANNOUNCED: usize = OBS_ROLL + MAX_ROLLS; // = 145
/// Zastavica "nema najave" (1)
const OBS_NO_ANNOUNCE: usize = OBS_ANNOUNCED + N_ROWS; // = 159

/// Gornji zbroj po stupcu, normaliziran s `MAX_UPPER` (4)
const OBS_UPPER: usize = OBS_NO_ANNOUNCE + 1; // = 160

/// Odredišni buffer rječničkog oblika opažanja; struktura samo posuđuje
/// memoriju koju je alocirao pozivatelj (Python, batch).
pub struct ObsDictMut<'a> {
    /// Ploča, indeks `c·14 + r`; `-1` je prazno polje
    pub board: &'a mut [i16; N_CELLS],
    /// Kockice kako ih vidi igrač (`dice_view()`)
    pub dice: &'a mut [u8; N_DICE],
    /// Redni broj bacanja u potezu (1–3)
    pub roll: &'a mut i8,
    /// Najavljeni redak, `-1` ako nema najave
    pub announced: &'a mut i8,
    /// Broj popunjenih polja
    pub turn: &'a mut i16,
}

impl GameState {
    /// Piše opažanje u rječničkom obliku u buffere pozivatelja, bez alokacije.
    pub fn write_obs_dict(&self, out: ObsDictMut<'_>) {
        for (c, col) in self.board.iter().enumerate() {
            out.board[c * N_ROWS..(c + 1) * N_ROWS].copy_from_slice(col);
        }
        out.dice.copy_from_slice(&self.dice_view());
        *out.roll = self.roll as i8;
        *out.announced = match self.announced {
            Some(r) => r as i8,
            None => -1,
        };
        *out.turn = self.filled as i16;
    }

    /// Piše opažanje u ravnom obliku od `FLAT_OBS_DIM` vrijednosti, bez alokacije.
    ///
    /// # Panics
    /// Ako `out.len() != FLAT_OBS_DIM`.
    pub fn write_obs_flat(&self, out: &mut [f32]) {
        assert_eq!(out.len(), FLAT_OBS_DIM);
        out.fill(0.0);
        for c in 0..N_COLS {
            for (r, &max) in MAX_SCORE.iter().enumerate() {
                let k = c * N_ROWS + r;
                let v = self.board[c][r];
                if v >= 0 {
                    out[OBS_FILLED + k] = 1.0;
                    out[OBS_SCORES + k] = v as f32 / max as f32;
                }
            }
        }

        for (i, &v) in self.dice_view().iter().enumerate() {
            out[OBS_DICE + i * DICE_FACES + (v as usize - 1)] = 1.0;
        }
        out[OBS_ROLL + self.roll as usize - 1] = 1.0;
        if let Some(r) = self.announced {
            out[OBS_ANNOUNCED + r as usize] = 1.0;
        } else {
            out[OBS_NO_ANNOUNCE] = 1.0;
        }

        for (c, col) in self.board.iter().enumerate() {
            let upper = scoring::column_totals(col).upper;
            out[OBS_UPPER + c] = upper as f32 / MAX_UPPER;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::testing::state_from;
    use crate::{Column, Config, Row};

    const PRAZNA: [[i16; N_ROWS]; N_COLS] = [[-1; N_ROWS]; N_COLS];

    fn flat(s: &GameState) -> [f32; FLAT_OBS_DIM] {
        let mut out = [0.0; FLAT_OBS_DIM];
        s.write_obs_flat(&mut out);
        out
    }

    fn dict(s: &GameState) -> ([i16; N_CELLS], [u8; N_DICE], i8, i8, i16) {
        let mut board = [0; N_CELLS];
        let mut dice = [0; N_DICE];
        let (mut roll, mut announced, mut turn) = (0, 0, 0);
        s.write_obs_dict(ObsDictMut {
            board: &mut board,
            dice: &mut dice,
            roll: &mut roll,
            announced: &mut announced,
            turn: &mut turn,
        });
        (board, dice, roll, announced, turn)
    }

    #[test]
    fn nova_partija_kockice_roll_i_nema_najave() {
        let s = state_from(1, Config::default(), PRAZNA, [6, 5, 2, 2, 1], 1, None);
        let out = flat(&s);

        let jedinice = [112, 119, 125, 134, 141, 142, 159];
        for (k, &v) in out.iter().enumerate() {
            let ocekivano = if jedinice.contains(&k) { 1.0 } else { 0.0 };
            assert_eq!(v, ocekivano, "indeks {k}");
        }
    }

    #[test]
    fn upisan_tris_u_slobodni_stupac() {
        let mut board = PRAZNA;
        board[Column::Free as usize][Row::Trips as usize] = 35;
        let s = state_from(1, Config::default(), board, [1, 2, 2, 5, 6], 1, None);
        let out = flat(&s);

        assert_eq!(out[37], 1.0);
        assert_eq!(out[93], 35.0 / 38.0);
    }

    #[test]
    fn najavljeni_redak() {
        let s = state_from(
            1,
            Config::default(),
            PRAZNA,
            [1, 2, 2, 5, 6],
            2,
            Some(Row::Trips),
        );
        let out = flat(&s);

        assert_eq!(out[145 + Row::Trips as usize], 1.0);
        assert_eq!(out[159], 0.0);
        assert_eq!(out[142], 0.0);
        assert_eq!(out[143], 1.0);
    }

    #[test]
    fn prazna_ploca_indeksi_0_111_su_nula() {
        let s = GameState::new(3, Config::default());
        let out = flat(&s);

        assert!(out[..112].iter().all(|&v| v == 0.0));
    }

    #[test]
    fn gornji_zbroj_ne_broji_prazna_polja() {
        let mut board = PRAZNA;
        board[0][Row::Ones as usize] = 3;
        board[0][Row::Sixes as usize] = 18;
        let s = state_from(1, Config::default(), board, [1, 2, 2, 5, 6], 1, None);
        let out = flat(&s);

        assert!((out[160] - 0.2).abs() < 1e-6);
        assert_eq!(&out[161..164], &[0.0, 0.0, 0.0]);
    }

    #[test]
    fn sve_vrijednosti_u_0_1_uz_gornji_zbroj_105() {
        let mut board = PRAZNA;
        for col in board.iter_mut() {
            *col = MAX_SCORE;
        }
        let s = state_from(
            1,
            Config::default(),
            board,
            [6, 6, 6, 6, 6],
            3,
            Some(Row::Yamb),
        );
        let out = flat(&s);

        assert!(out.iter().all(|v| (0.0..=1.0).contains(v)));
        assert_eq!(&out[160..164], &[1.0; 4]);
    }

    #[test]
    fn write_obs_flat_prepisuje_stari_buffer() {
        let s = GameState::new(5, Config::default());
        let mut out = [7.0; FLAT_OBS_DIM];
        s.write_obs_flat(&mut out);

        assert_eq!(out, flat(&s));
    }

    #[test]
    #[should_panic]
    fn flat_buffer_prekratak() {
        let s = GameState::new(1, Config::default());
        s.write_obs_flat(&mut [0.0; FLAT_OBS_DIM - 1]);
    }

    #[test]
    #[should_panic]
    fn flat_buffer_predug() {
        let s = GameState::new(1, Config::default());
        s.write_obs_flat(&mut [0.0; FLAT_OBS_DIM + 1]);
    }

    #[test]
    fn obs_dict_slozene_kockice_uz_sort_dice() {
        let s = state_from(1, Config::default(), PRAZNA, [6, 1, 5, 2, 2], 1, None);
        let (_, dice, ..) = dict(&s);

        assert_eq!(dice, [1, 2, 2, 5, 6]);
    }

    #[test]
    fn obs_dict_neslozene_kockice_bez_sort_dice() {
        let config = Config {
            sort_dice: false,
            ..Config::default()
        };
        let s = state_from(1, config, PRAZNA, [6, 1, 5, 2, 2], 1, None);
        let (_, dice, ..) = dict(&s);

        assert_eq!(dice, [6, 1, 5, 2, 2]);
    }

    #[test]
    fn obs_dict_ploca_roll_najava_i_turn() {
        let mut board = PRAZNA;
        board[Column::Free as usize][Row::Trips as usize] = 35;
        board[Column::Down as usize][Row::Ones as usize] = 3;
        let s = state_from(
            1,
            Config::default(),
            board,
            [1, 2, 2, 5, 6],
            2,
            Some(Row::Poker),
        );
        let (b, _, roll, announced, turn) = dict(&s);

        assert_eq!(b[37], 35);
        assert_eq!(b[0], 3);
        assert_eq!(b.iter().filter(|&&v| v == -1).count(), N_CELLS - 2);
        assert_eq!(roll, 2);
        assert_eq!(announced, Row::Poker as i8);
        assert_eq!(turn, 2);
    }

    #[test]
    fn obs_dict_bez_najave_je_minus_jedan() {
        let s = GameState::new(1, Config::default());
        let (_, _, roll, announced, turn) = dict(&s);

        assert_eq!(roll, 1);
        assert_eq!(announced, -1);
        assert_eq!(turn, 0);
    }
}
