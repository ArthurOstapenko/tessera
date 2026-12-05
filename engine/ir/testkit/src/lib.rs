//! Helpers that tests in every crate share.

mod compare;
mod epi;
mod fill;
mod gate;
mod hyper;
mod matvec;
mod mix;
mod net;
mod noise;
mod picked;
mod reference;
mod scratch;
mod tools;

pub use compare::{argmax, cosine_f32, max_abs_diff};
pub use fill::{fill, unit_keys, weights, weights_with, x_pair, x_pair_of};
pub mod graphs;
pub use net::{HttpReply, TCP_TIMEOUT, http_serve, tcp_bind, tcp_connect, tcp_pair, tcp_timeouts};
pub use noise::Noise;
pub use reference::{reference, references};
pub use scratch::{Scratch, scratch, stage};
pub use tools::{run, toolkit};
