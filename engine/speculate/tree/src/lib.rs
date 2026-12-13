//! Best-first Markov speculative trees and exact lossless verification.

pub mod builder;
pub mod eval;
pub mod topology;
pub mod verify;

pub use builder::{MarkovStep, build_gumbel, build_logits, build_markov, build_markov_gumbel};
pub use topology::SpecTree;
pub use verify::{
    ResidualTree, SampledVerify, TreeVerify, verify_direct, verify_greedy, verify_gumbel,
    verify_residual, verify_sampled,
};

/// Maximum nodes supported by the 64-bit ancestor mask.
pub const MAX_TREE_NODES: usize = 64;

/// Sentinel parent index marking a tree root node.
pub const ROOT_PARENT: u32 = u32::MAX;

/// Default verify node budget matching GB10 MXFP8 tiles.
pub const DEFAULT_BUDGET: usize = 16;

/// Default maximum children per tree node.
pub const DEFAULT_WIDTH: usize = 4;

/// Default maximum speculative tree depth beyond root.
pub const DEFAULT_DEPTH: usize = 7;

/// Default logit-drift scale for Gumbel-margin tree ranking.
pub const DEFAULT_GUMBEL_TAU: f32 = 0.55;

/// Validation or shape error for speculative tree operations.
#[derive(Clone, Copy, Debug, PartialEq, Eq, thiserror::Error)]
pub enum TreeError {
    #[error("speculative tree has no root node")]
    Empty,
    #[error("speculative tree has {len} nodes, exceeding {MAX_TREE_NODES}")]
    TooLarge { len: usize },
    #[error("speculative tree root must have parent -1")]
    BadRoot,
    #[error("tree node {node} has invalid parent {parent}")]
    BadParent { node: usize, parent: i32 },
    #[error("tree node {node} has depth {depth}, expected {want}")]
    BadDepth { node: usize, depth: u16, want: u16 },
    #[error("tree node {node} ancestor mask mismatch")]
    BadMask { node: usize },
    #[error("tree parent {parent} has duplicate child token {token}")]
    DuplicateChild { parent: usize, token: u32 },
    #[error("tree children adjacency does not match parents")]
    BadChildren,
    #[error("expected {want} elements, got {got}")]
    Length { want: usize, got: usize },
    #[error("invalid tree verification geometry")]
    Geometry,
}

/// Configuration for best-first speculative tree construction.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct TreeConfig {
    /// Total node budget including root (`1..=64`).
    pub budget: usize,
    /// Maximum children expanded per parent node.
    pub max_width: usize,
    /// Maximum depth below root (`0` means root only).
    pub max_depth: usize,
    /// Softmax temperature applied to draft scores.
    pub temp: f32,
    /// Log-odds noise scale for Gumbel margin ranking.
    pub gumbel_tau: f32,
}

impl Default for TreeConfig {
    fn default() -> Self {
        Self {
            budget: DEFAULT_BUDGET,
            max_width: DEFAULT_WIDTH,
            max_depth: DEFAULT_DEPTH,
            temp: 1.0,
            gumbel_tau: DEFAULT_GUMBEL_TAU,
        }
    }
}

impl TreeConfig {
    /// Returns a linear-chain config with `budget` nodes.
    pub fn linear(budget: usize) -> Self {
        Self {
            budget: budget.clamp(1, MAX_TREE_NODES),
            max_width: 1,
            max_depth: budget.saturating_sub(1),
            temp: 1.0,
            gumbel_tau: DEFAULT_GUMBEL_TAU,
        }
    }

    /// Returns a branching config capped by `budget` and `width`.
    pub fn budgeted(budget: usize, width: usize) -> Self {
        Self {
            budget: budget.clamp(1, MAX_TREE_NODES),
            max_width: width.clamp(1, MAX_TREE_NODES),
            ..Self::default()
        }
    }

    /// Parses optional `spec:tree_budget` and `spec:tree_width` knobs.
    pub fn from_knobs(knob: impl Fn(&str, &str) -> Option<usize>) -> Option<Self> {
        let budget = knob("spec", "tree_budget").unwrap_or(0);
        if budget == 0 {
            return None;
        }
        let width = knob("spec", "tree_width").unwrap_or(DEFAULT_WIDTH);
        Some(Self::budgeted(budget, width))
    }
}
