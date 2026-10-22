use crate::RewardMode::Dense;
use crate::{Action, Config, Error, GameState, Row};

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

    #[test]
    fn nedopustena_akcija_vraca_gresku() {
        assert_eq!(
            replay_frames(&snimka(vec![0])),
            Err(Error::IllegalAction(0))
        );
    }
}
