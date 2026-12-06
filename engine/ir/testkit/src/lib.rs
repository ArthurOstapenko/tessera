//! Helpers that tests in every crate share.

mod attend;
mod attn_res;
mod compare;
mod epi;
mod fill;
mod gate;
mod gate_blend;
mod gate_down;
mod hc_mix;
mod hc_post;
mod hyper;
mod matmul;
mod matvec;
mod mix;
mod narrow;
mod net;
mod noise;
mod norm_gate;
mod picked;
mod reference;
mod route;
mod scratch;
mod shared_mlp;
mod tools;

pub use compare::{argmax, cosine_f32, max_abs_diff};
pub use fill::{Placed, fill, fill_port, unit_keys, weights, weights_with, x_pair, x_pair_of};
pub mod graphs;
pub use net::{HttpReply, TCP_TIMEOUT, http_serve, tcp_bind, tcp_connect, tcp_pair, tcp_timeouts};
pub use noise::Noise;
pub use reference::{reference, references};
pub use scratch::{Scratch, scratch, stage};
pub use tools::{run, toolkit};
