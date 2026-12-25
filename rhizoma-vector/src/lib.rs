//! `rhizoma-vector` — vector math and derived vector sidecars (ADR-007).
//!
//! The crate keeps the verified default of Rhizoma: an **exact cosine scan**
//! over in-memory vectors (no vector database by default) with deterministic
//! tie-breaking by id, plus the opt-in derived structures around it:
//!
//! - [`exact_scan`]: exhaustive cosine scoring with bounded `top_k` selection;
//! - [`IvfIndex`]: opt-in IVF sidecar with deterministic seeded centroids,
//!   `nprobe` cell scan, exact parity at `nprobe >= n_cells` and a versioned
//!   snapshot blob;
//! - [`quantize_int8`]/[`dequantize`]: per-vector int8 quantisation with a
//!   bounded component error, plus sign-bit packing helpers;
//! - [`EmbeddingCache`]: versioned snapshot + append-only checksummed journal
//!   with corrupt-tail recovery.
//!
//! ADR-003 rule 3: this crate is pure — no filesystem, no network, no thread
//! spawning and no wall-clock reads. Sidecar `encode`/`decode` functions take
//! and return byte buffers ([`flate2`] compression happens in memory); paths,
//! seeds and clocks are injected by the caller. Every entry point validates its
//! inputs and returns a typed [`VectorError`] instead of panicking.

#![forbid(unsafe_code)]

mod cache;
mod codec;
mod error;
mod ivf;
mod math;
mod quantize;
mod scan;

pub use cache::{
    CacheEntry, CacheOp, EmbeddingCache, JOURNAL_FORMAT_VERSION, JournalReplay, JournalStats,
    SNAPSHOT_FORMAT_VERSION, append_journal, replay_journal,
};
pub use error::{VectorError, VectorResult};
pub use ivf::{IVF_SNAPSHOT_VERSION, IvfConfig, IvfIndex};
pub use math::{cosine_similarity, dot, l2, norm, validate_vector};
pub use quantize::{
    QuantizedVector, dequantize, hamming_distance, pack_sign_bits, quantize_int8,
    unpack_sign_bits,
};
pub use scan::{ScoredId, VectorEntry, exact_scan};
