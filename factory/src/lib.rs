//! Fábrica mínima: un bucle que propone, mide y conserva el ganador.

#![forbid(unsafe_code)]

mod cli;
mod credit;
mod python_lib;
mod research;

pub use cli::dispatch;
