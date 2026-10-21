/// Broj mogućih akcija - 32 reroll, 56 zapisa u polje, 14 najavi
pub const N_ACTIONS: usize = 102;

/// Broj stupaca
pub const N_COLS: usize = 4;

/// Broj redova
pub const N_ROWS: usize = 14;

/// Broj kockica
pub const N_DICE: usize = 5;

/// Ukupan broj polja
pub const N_CELLS: usize = 56;

/// Ukupna duljina liste brojeva za budućeg agenta
pub const FLAT_OBS_DIM: usize = 164;

#[repr(u8)]
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub enum Column {
    Down = 0,
    Up = 1,
    Free = 2,
    Announce = 3,
}

#[repr(u8)]
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub enum Row {
    Ones = 0,
    Twos = 1,
    Threes = 2,
    Fours = 3,
    Fives = 4,
    Sixes = 5,
    Max = 6,
    Min = 7,
    TwoPairs = 8,
    Trips = 9,
    Straight = 10,
    Full = 11,
    Poker = 12,
    Yamb = 13,
}

impl Column {
    pub const ALL: [Column; 4] = [Column::Down, Column::Up, Column::Free, Column::Announce];
}

impl Row {
    pub const ALL: [Row; 14] = [
        Row::Ones,
        Row::Twos,
        Row::Threes,
        Row::Fours,
        Row::Fives,
        Row::Sixes,
        Row::Max,
        Row::Min,
        Row::TwoPairs,
        Row::Trips,
        Row::Straight,
        Row::Full,
        Row::Poker,
        Row::Yamb,
    ];
}

#[derive(thiserror::Error, Debug, Clone, PartialEq, Eq)]
pub enum Error {
    #[error("nedopuštena akcija {0}")]
    IllegalAction(u8),
    #[error("neispravna akcija {0} (dopušteno 0-101)")]
    InvalidAction(u8),
    #[error("partija je završila")]
    GameOver,
    #[error("neispravna postavka {0}")]
    InvalidConfig(String),
}

impl TryFrom<u8> for Column {
    type Error = Error;
    fn try_from(v: u8) -> Result<Self, Self::Error> {
        Column::ALL
            .get(v as usize)
            .copied()
            .ok_or(Error::InvalidAction(v))
    }
}

impl TryFrom<u8> for Row {
    type Error = Error;
    fn try_from(v: u8) -> Result<Self, Self::Error> {
        Row::ALL
            .get(v as usize)
            .copied()
            .ok_or(Error::InvalidAction(v))
    }
}

/// Akcija kao broj 0-101
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct Action(pub u8);

/// Dekodirana akcija
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum ActionKind {
    Reroll { mask: u8 },
    Write { col: Column, row: Row },
    Announce { row: Row },
}

impl Action {
    pub fn decode(action: u8) -> Result<ActionKind, Error> {
        match action {
            0..=31 => Ok(ActionKind::Reroll { mask: action }),
            32..=87 => {
                let index = action - 32;
                Ok(ActionKind::Write {
                    col: Column::try_from(index / 14)?,
                    row: Row::try_from(index % 14)?,
                })
            }
            88..=101 => {
                let index = action - 88;
                Ok(ActionKind::Announce {
                    row: Row::try_from(index)?,
                })
            }
            _ => Err(Error::InvalidAction(action)),
        }
    }
}

impl ActionKind {
    pub fn encode(self) -> u8 {
        match self {
            ActionKind::Reroll { mask } => mask,
            ActionKind::Write { col, row } => 32 + col as u8 * 14 + row as u8,
            ActionKind::Announce { row } => 88 + row as u8,
        }
    }
}

/// Načini dodjele nagrade agentu
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum RewardMode {
    Dense,
    Sparse,
}

/// Postavke igre
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct Config {
    pub sort_dice: bool,
    pub reward_mode: RewardMode,
}

/// Zadane postavke
impl Default for Config {
    fn default() -> Self {
        Config {
            sort_dice: true,
            reward_mode: RewardMode::Dense,
        }
    }
}

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct StepOutcome {
    pub reward: i32,
    pub done: bool,
    pub written: Option<(Column, Row, i16)>,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn decode_primjeri() {
        assert_eq!(
            Action::decode(59),
            Ok(ActionKind::Write {
                col: Column::Up,
                row: Row::Yamb
            })
        );
        assert_eq!(
            Action::decode(83),
            Ok(ActionKind::Write {
                col: Column::Announce,
                row: Row::Trips
            })
        );
        assert_eq!(
            Action::decode(97),
            Ok(ActionKind::Announce { row: Row::Trips })
        );
    }

    #[test]
    fn decode_encode_sve_akcije() {
        for action in 0..=101 {
            let kind = Action::decode(action).unwrap();
            assert_eq!(kind.encode(), action)
        }

        for action in 102..=255 {
            assert_eq!(Action::decode(action), Err(Error::InvalidAction(action)))
        }

        assert_eq!(Column::try_from(4), Err(Error::InvalidAction(4)));
        assert_eq!(Row::try_from(14), Err(Error::InvalidAction(14)));
    }
}
