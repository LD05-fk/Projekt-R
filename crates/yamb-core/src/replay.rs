use crate::RewardMode::Dense;
use crate::{Action, Config, Error, GameState, MultiGame, MultiObsDictMut, N_CELLS, Row};

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Replay {
    pub seed: u64,
    pub sort_dice: bool,
    pub actions: Vec<u8>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Frame {
    pub step: u16,
    pub action: Option<u8>,
    pub board: [[i16; 14]; 4],
    pub dice: [u8; 5],
    pub roll: u8,
    pub announced: Option<Row>,
    pub reward: i32,
    pub total: i32,
}

fn frame(state: &GameState, step: u16, action: Option<u8>, reward: i32) -> Frame {
    Frame {
        step,
        action,
        reward,
        board: *state.board(),
        dice: state.dice_view(),
        roll: state.roll(),
        announced: state.announced(),
        total: state.total(),
    }
}

pub fn replay_frames(replay: &Replay) -> Result<Vec<Frame>, Error> {
    let mut state = GameState::new(
        replay.seed,
        Config {
            sort_dice: replay.sort_dice,
            reward_mode: Dense,
        },
    );
    let mut okviri = Vec::with_capacity(replay.actions.len() + 1);
    okviri.push(frame(&state, 0, None, 0));
    for (i, &action) in replay.actions.iter().enumerate() {
        let ishod = state.step(Action(action))?;
        okviri.push(frame(&state, (i + 1) as u16, Some(action), ishod.reward));
    }
    Ok(okviri)
}

/// Stanje partije više igrača nakon jedne akcije (`step` 0 = prije prve akcije).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MultiFrame {
    pub step: u16,
    pub seat: u8,           // sjedalo koje je odigralo akciju (u početnom okviru 0)
    pub action: Option<u8>, // None za početni okvir
    pub boards: [[[i16; 14]; 4]; 4], // ploče po sjedalu; nepostojeća sjedala su -1
    pub dice: [u8; 5],      // dice, roll i announced su sjedala `seat`, nakon akcije
    pub roll: u8,
    pub announced: Option<Row>,
    pub reward: i32,      // dense nagrada sjedala `seat`; 0 za početni okvir
    pub totals: [i32; 4], // -1 za nepostojeća sjedala
}

fn multi_frame(
    game: &MultiGame,
    broj_igraca: usize,
    step: u16,
    seat: u8,
    action: Option<u8>,
    reward: i32,
) -> MultiFrame {
    let mut boards = [[[-1; 14]; 4]; 4];
    for (i, board) in boards.iter_mut().enumerate().take(broj_igraca) {
        *board = *game.board(i as u8);
    }

    // Kockice, bacanje i najava čitaju se iz opažanja; ostala polja ovdje ne trebaju.
    let mut dice = [0; 5];
    let (mut roll, mut najava) = (0, 0);
    game.write_obs_dict(
        seat,
        MultiObsDictMut {
            board: &mut [0; N_CELLS],
            dice: &mut dice,
            roll: &mut roll,
            announced: &mut najava,
            turn: &mut 0,
            totals: &mut [0; 4],
            filled: &mut [0; 4],
            seat: &mut 0,
            num_players: &mut 0,
        },
    );
    let announced = if najava == -1 {
        None
    } else {
        Some(Row::try_from(najava as u8).expect("najava je redak 0-13"))
    };

    MultiFrame {
        step,
        seat,
        action,
        boards,
        dice,
        roll: roll as u8,
        announced,
        reward,
        totals: game.totals(),
    }
}

/// Ponovno odigra snimku partije više igrača; okvir prije prve i nakon svake akcije.
pub fn replay_match_frames(
    seeds: &[u64],
    sort_dice: bool,
    actions: &[u8],
) -> Result<Vec<MultiFrame>, Error> {
    let config = Config {
        sort_dice,
        reward_mode: Dense,
    };
    let n = seeds.len();
    let mut game = MultiGame::new(n as u8, seeds, config)?;

    let mut okviri = Vec::with_capacity(actions.len() + 1);
    okviri.push(multi_frame(&game, n, 0, 0, None, 0));
    for (i, &action) in actions.iter().enumerate() {
        // `ishod.seat` je sjedalo koje je igralo; nakon upisa je na potezu već iduće.
        let ishod = game.step(Action(action))?;
        let step = (i + 1) as u16;
        okviri.push(multi_frame(
            &game,
            n,
            step,
            ishod.seat,
            Some(action),
            ishod.reward,
        ));
    }
    Ok(okviri)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn snimka(actions: Vec<u8>) -> Replay {
        Replay {
            seed: 1,
            sort_dice: true,
            actions,
        }
    }

    #[test]
    fn prazna_snimka_daje_jedan_okvir() {
        let okviri = replay_frames(&snimka(vec![])).unwrap();
        assert_eq!(okviri.len(), 1);
        assert_eq!(okviri[0].step, 0);
        assert_eq!(okviri[0].action, None);
        assert_eq!(okviri[0].reward, 0);
    }

    #[test]
    fn tri_akcije_daju_cetiri_okvira() {
        let okviri = replay_frames(&snimka(vec![1, 2, 32])).unwrap();
        assert_eq!(okviri.len(), 4);
        for (i, okvir) in okviri.iter().enumerate() {
            assert_eq!(okvir.step, i as u16);
        }
        let akcije: Vec<_> = okviri.iter().map(|o| o.action).collect();
        assert_eq!(akcije, [None, Some(1), Some(2), Some(32)]);
    }
}
