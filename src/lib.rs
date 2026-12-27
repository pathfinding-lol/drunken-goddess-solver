//! reflux-solver: exact turn solver and live advisor for Drunken Goddess Reflux
//! (Steam: PUKEY GODDESS SHOT TRICK), Ver.1.0.2.

pub mod api;
pub mod campaign;
pub mod change;
pub mod cli;
pub mod data;
pub mod format;
pub mod live;
pub mod server;
pub mod shelf;
pub mod solver;
pub mod types;
pub mod value;
pub mod value_clean;
pub mod value_model;

pub const SOLVER_NAME: &str = "reflux-solver";
pub const SOLVER_VERSION: &str = env!("CARGO_PKG_VERSION");
