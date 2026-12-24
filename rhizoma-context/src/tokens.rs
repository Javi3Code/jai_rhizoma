//! Token counting and the strict token budget.
//!
//! The default counter is the audited stdlib heuristic of
//! `src/rhizoma/context/context_builder.py`: one token per four characters,
//! rounded up, so every non-empty string costs at least one token and empty
//! text costs zero:
//!
//! ```text
//! tokens = (chars + 3) / 4
//! ```
//!
//! It is deliberately a heuristic, not a tokenizer: it needs no model data, is
//! pure and stable across runs. Callers that need exact counts inject their own
//! [`TokenCounter`].

/// Characters per token in the default heuristic.
pub const CHARS_PER_TOKEN: usize = 4;

/// The deterministic stdlib token-count heuristic (`estimate_tokens`).
#[must_use]
pub fn estimate_tokens(text: &str) -> usize {
    text.chars().count().div_ceil(CHARS_PER_TOKEN)
}

/// Counts the tokens of one rendered section.
///
/// The audited builder accepts an injectable `token_counter`; this is its Rust
/// seam. Implementations must be deterministic and pure.
pub trait TokenCounter {
    /// Tokens charged for one section's rendered text.
    fn count(&self, text: &str) -> usize;
}

/// The default counter: [`estimate_tokens`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct HeuristicTokenCounter;

impl TokenCounter for HeuristicTokenCounter {
    fn count(&self, text: &str) -> usize {
        estimate_tokens(text)
    }
}

/// A strict token budget for one assembled packet.
///
/// A budget of zero is the documented degenerate case of the audited builder:
/// an empty packet with every candidate dropped for budget. [`TokenBudget::UNBOUNDED`]
/// is the measurement budget: nothing is dropped, so the reported usage is the
/// full cost of the candidate set.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct TokenBudget {
    max_tokens: usize,
}

impl TokenBudget {
    /// A budget of `1 << 62` tokens: large enough to never drop anything, used
    /// to measure the packed usage of an item set.
    pub const UNBOUNDED: usize = 1 << 62;

    /// Builds a budget of `max_tokens` tokens.
    #[must_use]
    pub const fn new(max_tokens: usize) -> Self {
        Self { max_tokens }
    }

    /// Builds the measurement budget ([`TokenBudget::UNBOUNDED`]).
    #[must_use]
    pub const fn unbounded() -> Self {
        Self {
            max_tokens: Self::UNBOUNDED,
        }
    }

    /// The budget ceiling, in tokens.
    #[must_use]
    pub const fn max_tokens(&self) -> usize {
        self.max_tokens
    }

    /// Tokens left after `used` were charged (saturating at zero).
    #[must_use]
    pub const fn remaining(&self, used: usize) -> usize {
        self.max_tokens.saturating_sub(used)
    }

    /// Whether `cost` more tokens fit after `used` were charged.
    #[must_use]
    pub const fn fits(&self, used: usize, cost: usize) -> bool {
        used.saturating_add(cost) <= self.max_tokens
    }
}
