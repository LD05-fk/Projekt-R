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

    /// Odigra partiju politikom „prva dopuštena akcija”; vraća (Σ nagrada, broj upisa)
    fn odigraj_prvom_dopustenom(s: &mut GameState) -> (i32, u32) {
        let mut zbroj = 0;
        let mut upisi = 0;
        while !s.is_over() {
            let a = s
                .legal_mask()
                .iter()
                .position(|&m| m)
                .expect("partija nije gotova");
            let out = s.step(Action(a as u8)).unwrap();
            zbroj += out.reward;
            if out.written.is_some() {
                upisi += 1;
            }
            assert_eq!(out.done, s.is_over(), "done samo na zadnjem upisu");
        }
        (zbroj, upisi)
    }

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
        // bez slaganja bit i je kockica na poziciji i kako je pala
        let mut s = state_from(
            42,
            Config {
                sort_dice: false,
                ..Config::default()
            },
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
    fn reroll_kod_sort_dice_gleda_slozeni_prikaz() {
        // D23 pale su [5,2,6,2,1], prikaz [1,2,2,5,6]; bitovi 0 i 4 bacaju 1 i 6
        let mut s = state_from(
            42,
            Config::default(),
            [[-1; 14]; 4],
            [5, 2, 6, 2, 1],
            1,
            None,
        );
        assert_eq!(s.dice_view(), [1, 2, 2, 5, 6]);

        s.step(Action(17)).unwrap();

        let d = s.dice_view();
        assert_eq!(d, dice::sorted(d), "kockice ostaju složene");
        let mut ostale = d.to_vec();
        for v in [2, 2, 5] {
            let i = ostale
                .iter()
                .position(|&x| x == v)
                .expect("zadržana kockica");
            ostale.remove(i);
        }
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

        // novo bacanje, složeno jer je sort_dice uključen
        assert_eq!(s.dice, dice::sorted(ocekivano));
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
        // složeno [1,2,5,5,5]: bacaju se 1 i 2 s pozicija 0 i 1
        s.step(Action(0b00011)).unwrap();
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

    #[test]
    fn column_totals_i_total() {
        let col = [3, 8, 12, 16, 15, 18, 28, 8, 32, 35, 50, 67, 62, 75];
        let s = state_from(42, Config::default(), [col; 4], [1; 5], 1, None);

        for ct in s.column_totals() {
            assert_eq!(ct.total, 483);
        }
        assert_eq!(s.total(), 4 * 483);
    }

    #[test]
    fn dense_bonus_pri_prelasku_60() {
        // dolje: gornji 54, šestice 18 → 18 + 30
        let mut board = [[-1; 14]; 4];
        board[0][..5].copy_from_slice(&[3, 8, 12, 16, 15]);
        let mut s = state_from(42, Config::default(), board, [6, 6, 6, 2, 1], 1, None);

        let out = s.step(Action(37)).unwrap();

        assert_eq!(out.reward, 48);
        assert_eq!(out.written, Some((Column::Down, Row::Sixes, 18)));
        assert_eq!(s.column_totals()[0].bonus, 30);
        assert!(s.upper_bonus_paid[0]);
    }

    #[test]
    fn dense_bonus_tocno_na_60() {
        // slobodni gornji 55, petice 5 → 60
        let mut board = [[-1; 14]; 4];
        board[2][..6].copy_from_slice(&[4, 6, 9, 12, -1, 24]);
        let mut s = state_from(42, Config::default(), board, [5, 1, 2, 3, 4], 1, None);

        assert_eq!(s.step(Action(64)).unwrap().reward, 35);
    }

    #[test]
    fn bonus_se_isplacuje_jednom() {
        let mut board = [[-1; 14]; 4];
        board[2][..4].copy_from_slice(&[5, 10, 15, 20]);
        let mut s = state_from(42, Config::default(), board, [5; 5], 1, None);

        // petice 25 → gornji 75: 25 + 30
        assert_eq!(s.step(Action(64)).unwrap().reward, 55);

        // šestice 12 u isti stupac: gornji je i dalje ≥ 60, ali bez novih +30
        set_dice(&mut s, [6, 6, 1, 1, 1]);
        assert_eq!(s.step(Action(65)).unwrap().reward, 12);
        assert_eq!(s.column_totals()[2].bonus, 30);
    }

    #[test]
    fn dense_srednji_dio_pri_upisu_zadnjeg_od_tri() {
        // slobodni: jedinice 2, max 27; min 9 → samo srednji (27 − 9)·2
        let mut board = [[-1; 14]; 4];
        board[2][Row::Ones as usize] = 2;
        board[2][Row::Max as usize] = 27;
        let mut s = state_from(42, Config::default(), board, [1, 1, 2, 2, 3], 1, None);

        let out = s.step(Action(67)).unwrap();

        assert_eq!(out.reward, 36);
        assert_eq!(out.written, Some((Column::Free, Row::Min, 9)));
        assert!(s.middle_paid[2]);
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
    fn max_i_min_sami_ne_daju_nagradu() {
        // P36, P38 slobodni: jedinice 3, min 20; max 15 → srednji 0 (max < min)
        let mut board = [[-1; 14]; 4];
        board[2][Row::Ones as usize] = 3;
        board[2][Row::Min as usize] = 20;
        let mut s = state_from(42, Config::default(), board, [1, 2, 3, 4, 5], 1, None);

        let out = s.step(Action(66)).unwrap();

        assert_eq!(out.reward, 0);
        assert_eq!(out.written, Some((Column::Free, Row::Max, 15)));

        // max bez jedinica i mina
        let mut s = GameState::new(42, Config::default());
        set_dice(&mut s, [6; 5]);
        assert_eq!(s.step(Action(66)).unwrap().reward, 0);
    }

    #[test]
    fn sparse_daje_0_do_zadnjeg_upisa() {
        // isti upis kao u dense_bonus_pri_prelasku_60
        let mut board = [[-1; 14]; 4];
        board[0][..5].copy_from_slice(&[3, 8, 12, 16, 15]);
        let mut s = state_from(42, sparse(), board, [6, 6, 6, 2, 1], 1, None);

        let out = s.step(Action(37)).unwrap();

        assert_eq!(out.reward, 0);
        assert!(!out.done);
        // zastavica se postavlja i kad se nagrada ne vraća
        assert!(s.upper_bonus_paid[0]);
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
    fn zbroj_dense_nagrada_jednak_totalu() {
        for seed in 0..100 {
            let mut s = GameState::new(seed, Config::default());

            let (zbroj, upisi) = odigraj_prvom_dopustenom(&mut s);

            assert_eq!(upisi, 56, "seed {seed}");
            assert_eq!(zbroj, s.total(), "seed {seed}");
            assert_eq!(s.step(Action(1)), Err(Error::GameOver));
        }
    }

    #[test]
    fn zbroj_sparse_nagrada_jednak_totalu() {
        for seed in 0..100 {
            let mut dense = GameState::new(seed, Config::default());
            let mut s = GameState::new(seed, sparse());

            let (zbroj, _) = odigraj_prvom_dopustenom(&mut s);
            odigraj_prvom_dopustenom(&mut dense);

            assert_eq!(zbroj, s.total(), "seed {seed}");
            // način nagrade ne mijenja tijek partije
            assert_eq!(s.board(), dense.board(), "seed {seed}");
        }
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
