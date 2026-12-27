//! Live game state reader (external process memory reader for the shipping game, build 27430232).
//!
//! Implemented by the live-reader subagent. Keeps everything outside the game folder: no DLLs,
//! no UE4SS install, read-only process access.

pub mod process;
pub mod state;
pub mod ue5;

use crate::types::StateInput;
use serde::Serialize;
use serde_json::Value;

#[derive(Clone, Debug, Serialize)]
pub struct LiveSnapshot {
    pub ok: bool,
    pub attached: bool,
    pub pid: Option<u32>,
    pub phase: Option<String>,
    /// State in the exact `StateInput` shape, when a match is live and readable.
    pub state: Option<StateInput>,
    /// Diagnostic notes for the user and for debugging.
    pub notes: Vec<String>,
    /// Raw fields read from the game, for transparency.
    pub raw: Value,
}

/// Find the running `PUKEY_GODDESS_SHOT_TRICK-Win64-Shipping.exe` process.
pub fn find_game_pid() -> Option<u32> {
    state::find_game_pid()
}

/// Attach to the game (or use `pid_override`), read the visible state and return a snapshot.
pub fn read_snapshot(pid_override: Option<u32>) -> LiveSnapshot {
    state::read_snapshot(pid_override)
}
