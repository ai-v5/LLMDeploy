//! Local inference gateway with bounded, streaming request admission.
#![forbid(unsafe_code)]
pub mod admission;
mod direct;
pub mod metrics;
pub mod request;
mod server;
mod wire;
pub use direct::{ModelPolicy, Target};
pub use server::{Config, Gateway, Routes};
