//! Pravila igre Yamb (hrvatska verzija, 5 kockica, 4 stupca).

mod dice;
pub mod rng;
mod state;
pub mod types;

mod batch;
pub mod bots;
mod obs;
mod replay;
mod rules;

pub mod scoring;
#[cfg(any(test, feature = "test-utils"))]
pub mod testing;

pub use batch::{Batch, BatchError, BatchOut, ObsOut};
pub use obs::ObsDictMut;
pub use replay::{Frame, Replay, replay_frames};
pub use state::GameState;
pub use types::*;
/// Verzija pravila; mijenja se samo kad se promijene pravila ili ugovor snimki.
pub const RULES_VERSION: &str = "hr-5d-v1";
