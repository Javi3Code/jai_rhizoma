//! Opt-in IVF approximate index (ADR-007: persistence-optional sidecar,
//! fingerprint-validated, opt-in; the exact scan stays the default).
//!
//! The index partitions the pool into `n_cells` Voronoi cells with a
//! deterministic seeded k-means (SplitMix64 seed + Lloyd refinement). A search
//! probes the `nprobe` nearest cells and scores their entries with the same
//! [`cosine_similarity`] and the same bounded top-k selector as [`exact_scan`],
//! so `nprobe >= n_cells` reproduces the exact scan scores byte-for-byte.
//!
//! The snapshot is a versioned, checksummed, zlib-compressed blob: `encode` and
//! `decode` are pure in-memory operations (ADR-003 rule 3: no I/O in the crate).

use std::collections::BTreeSet;

use serde::{Deserialize, Serialize};

use crate::codec::{decode_blob, encode_blob, from_json, to_json};
use crate::error::{VectorError, VectorResult};
use crate::math::{cosine_similarity, validate_vector};
use crate::scan::{ScoredId, VectorEntry, select_top_k};

/// Version tag of the IVF snapshot format.
pub const IVF_SNAPSHOT_VERSION: u32 = 1;

const IVF_MAGIC: [u8; 4] = *b"RZIV";
const IVF_KIND: &str = "ivf snapshot";

/// Build parameters of an [`IvfIndex`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct IvfConfig {
    /// Requested number of cells; clamped to the pool size at build time.
    pub n_cells: usize,
    /// Seed of the deterministic centroid initialisation.
    pub seed: u64,
    /// Maximum Lloyd refinement rounds (at least one assignment pass always runs).
    pub iterations: u32,
}

impl Default for IvfConfig {
    fn default() -> Self {
        Self {
            n_cells: 8,
            seed: 0,
            iterations: 16,
        }
    }
}

impl IvfConfig {
    /// Builds a configuration with the default iteration budget.
    pub fn new(n_cells: usize, seed: u64) -> Self {
        Self {
            n_cells,
            seed,
            ..Self::default()
        }
    }
}

/// Deterministic SplitMix64 generator (no external RNG dependency, no entropy).
struct SplitMix64 {
    state: u64,
}

impl SplitMix64 {
    fn from_seed(seed: u64) -> Self {
        Self { state: seed }
    }

    fn next_u64(&mut self) -> u64 {
        self.state = self.state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }
}

fn squared_l2(a: &[f32], b: &[f32]) -> f64 {
    a.iter()
        .zip(b)
        .map(|(x, y)| {
            let delta = f64::from(*x) - f64::from(*y);
            delta * delta
        })
        .sum()
}

fn assign_cells(entries: &[VectorEntry], centroids: &[Vec<f32>]) -> Vec<usize> {
    entries
        .iter()
        .map(|entry| {
            let mut best_index = 0usize;
            let mut best_distance = squared_l2(&entry.vector, &centroids[0]);
            for (index, centroid) in centroids.iter().enumerate().skip(1) {
                let distance = squared_l2(&entry.vector, centroid);
                if distance < best_distance {
                    best_index = index;
                    best_distance = distance;
                }
            }
            best_index
        })
        .collect()
}

fn recompute_centroids(
    entries: &[VectorEntry],
    assignments: &[usize],
    centroids: &mut [Vec<f32>],
) {
    let dimension = entries[0].vector.len();
    for (cell_index, centroid) in centroids.iter_mut().enumerate() {
        let mut sums = vec![0.0f64; dimension];
        let mut count = 0usize;
        for (entry, &assigned) in entries.iter().zip(assignments) {
            if assigned == cell_index {
                count += 1;
                for (sum, value) in sums.iter_mut().zip(&entry.vector) {
                    *sum += f64::from(*value);
                }
            }
        }
        if count > 0 {
            let divisor = count as f64;
            for (slot, sum) in centroid.iter_mut().zip(sums) {
                *slot = (sum / divisor) as f32;
            }
        }
    }
}

/// Serializable snapshot body of an [`IvfIndex`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
struct IvfSnapshot {
    config: IvfConfig,
    n_cells: usize,
    dimension: usize,
    centroids: Vec<Vec<f32>>,
    cells: Vec<Vec<VectorEntry>>,
    len: usize,
}

/// Opt-in IVF approximate index over a fixed embedding pool.
#[derive(Debug, Clone, PartialEq)]
pub struct IvfIndex {
    config: IvfConfig,
    dimension: usize,
    centroids: Vec<Vec<f32>>,
    cells: Vec<Vec<VectorEntry>>,
    len: usize,
}

impl IvfIndex {
    /// Trains the index with deterministic seeded centroids.
    ///
    /// The pool must be non-empty, share one dimension and carry unique ids;
    /// `config.n_cells` must be at least one and is clamped to the pool size.
    pub fn build(entries: &[VectorEntry], config: IvfConfig) -> VectorResult<Self> {
        if config.n_cells == 0 {
            return Err(VectorError::InvalidInput(
                "n_cells must be at least 1".to_string(),
            ));
        }
        if entries.is_empty() {
            return Err(VectorError::InvalidInput(
                "cannot build an ivf index from an empty pool".to_string(),
            ));
        }
        validate_vector(&entries[0].vector)?;
        let dimension = entries[0].vector.len();
        let mut seen: BTreeSet<&str> = BTreeSet::new();
        for entry in entries {
            validate_vector(&entry.vector)?;
            if entry.vector.len() != dimension {
                return Err(VectorError::DimensionMismatch {
                    expected: dimension,
                    found: entry.vector.len(),
                });
            }
            if !seen.insert(entry.id.as_str()) {
                return Err(VectorError::InvalidInput(format!(
                    "duplicate entry id in ivf pool: {}",
                    entry.id
                )));
            }
        }

        let n_cells = config.n_cells.min(entries.len());
        let mut rng = SplitMix64::from_seed(config.seed);
        let mut order: Vec<usize> = (0..entries.len()).collect();
        for position in (1..order.len()).rev() {
            let swap_with = (rng.next_u64() % (position as u64 + 1)) as usize;
            order.swap(position, swap_with);
        }
        let mut centroids: Vec<Vec<f32>> = order[..n_cells]
            .iter()
            .map(|&index| entries[index].vector.clone())
            .collect();

        let rounds = config.iterations.max(1);
        let mut assignments: Vec<usize> = Vec::new();
        for _ in 0..rounds {
            let next = assign_cells(entries, &centroids);
            let converged = !assignments.is_empty() && assignments == next;
            assignments = next;
            if converged {
                break;
            }
            recompute_centroids(entries, &assignments, &mut centroids);
        }

        let mut cells: Vec<Vec<VectorEntry>> = vec![Vec::new(); n_cells];
        for (index, entry) in entries.iter().enumerate() {
            cells[assignments[index]].push(entry.clone());
        }

        Ok(Self {
            config,
            dimension,
            centroids,
            cells,
            len: entries.len(),
        })
    }

    /// Number of effective cells (clamped to the pool size).
    pub fn n_cells(&self) -> usize {
        self.cells.len()
    }

    /// Dimension every vector in the index shares.
    pub fn dimension(&self) -> usize {
        self.dimension
    }

    /// Number of indexed vectors.
    pub fn len(&self) -> usize {
        self.len
    }

    /// Whether the index holds no vectors (never true for a built index).
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// The configuration the index was built with.
    pub fn config(&self) -> IvfConfig {
        self.config
    }

    /// Searches the `nprobe` cells nearest to the query.
    ///
    /// `nprobe >= n_cells()` scans every cell and therefore reproduces
    /// [`exact_scan`] scores and ordering byte-for-byte. `nprobe == 0` or
    /// `top_k == 0` yields an empty result after validating the query.
    pub fn search(
        &self,
        query: &[f32],
        nprobe: usize,
        top_k: usize,
    ) -> VectorResult<Vec<ScoredId>> {
        validate_vector(query)?;
        if query.len() != self.dimension {
            return Err(VectorError::DimensionMismatch {
                expected: self.dimension,
                found: query.len(),
            });
        }
        if nprobe == 0 || top_k == 0 {
            return Ok(Vec::new());
        }
        let probe = nprobe.min(self.cells.len());
        let mut cell_distances: Vec<(f64, usize)> = self
            .centroids
            .iter()
            .enumerate()
            .map(|(index, centroid)| (squared_l2(query, centroid), index))
            .collect();
        cell_distances.sort_by(|a, b| a.0.total_cmp(&b.0).then_with(|| a.1.cmp(&b.1)));
        let mut selected: Vec<usize> = cell_distances
            .iter()
            .take(probe)
            .map(|(_, index)| *index)
            .collect();
        selected.sort_unstable();

        let scored = selected
            .into_iter()
            .flat_map(|cell_index| self.cells[cell_index].iter())
            .map(|entry| {
                cosine_similarity(query, &entry.vector).map(|score| (entry.id.clone(), score))
            });
        select_top_k(scored, top_k)
    }

    /// Encodes the index into the versioned, checksummed snapshot blob.
    pub fn encode(&self) -> VectorResult<Vec<u8>> {
        let snapshot = IvfSnapshot {
            config: self.config,
            n_cells: self.cells.len(),
            dimension: self.dimension,
            centroids: self.centroids.clone(),
            cells: self.cells.clone(),
            len: self.len,
        };
        let payload = to_json(&snapshot, IVF_KIND)?;
        encode_blob(&IVF_MAGIC, IVF_SNAPSHOT_VERSION, &payload)
    }

    /// Decodes and re-validates a snapshot blob; unknown versions are refused loudly.
    pub fn decode(bytes: &[u8]) -> VectorResult<Self> {
        let corrupt = |reason: String| VectorError::Corrupt {
            kind: IVF_KIND,
            reason,
        };
        let payload = decode_blob(&IVF_MAGIC, IVF_KIND, IVF_SNAPSHOT_VERSION, bytes)?;
        let snapshot: IvfSnapshot = from_json(&payload, IVF_KIND)?;
        if snapshot.config.n_cells == 0 {
            return Err(corrupt("config.n_cells must be at least 1".to_string()));
        }
        if snapshot.dimension == 0 {
            return Err(corrupt(
                "dimension must be greater than zero".to_string(),
            ));
        }
        if snapshot.n_cells == 0 {
            return Err(corrupt(
                "snapshot must contain at least one cell".to_string(),
            ));
        }
        if snapshot.centroids.len() != snapshot.n_cells
            || snapshot.cells.len() != snapshot.n_cells
        {
            return Err(corrupt(format!(
                "cell count {} does not match centroid count {} and cell block count {}",
                snapshot.n_cells,
                snapshot.centroids.len(),
                snapshot.cells.len()
            )));
        }
        if snapshot.n_cells > snapshot.config.n_cells {
            return Err(corrupt(
                "effective cells exceed configured n_cells".to_string(),
            ));
        }
        for centroid in &snapshot.centroids {
            if centroid.len() != snapshot.dimension {
                return Err(corrupt(format!(
                    "centroid dimension mismatch: expected {}, found {}",
                    snapshot.dimension,
                    centroid.len()
                )));
            }
            if !centroid.iter().all(|value| value.is_finite()) {
                return Err(corrupt("non-finite centroid component".to_string()));
            }
        }
        let mut ids: BTreeSet<&str> = BTreeSet::new();
        let mut total = 0usize;
        for cell in &snapshot.cells {
            for entry in cell {
                validate_vector(&entry.vector)
                    .map_err(|error| corrupt(format!("invalid entry vector: {error}")))?;
                if entry.vector.len() != snapshot.dimension {
                    return Err(corrupt(format!(
                        "entry dimension mismatch: expected {}, found {}",
                        snapshot.dimension,
                        entry.vector.len()
                    )));
                }
                if !ids.insert(entry.id.as_str()) {
                    return Err(corrupt(format!("duplicate entry id: {}", entry.id)));
                }
                total += 1;
            }
        }
        if total != snapshot.len {
            return Err(corrupt(format!(
                "declared length {} does not match {total} entries",
                snapshot.len
            )));
        }
        if total == 0 {
            return Err(corrupt("snapshot contains no entries".to_string()));
        }
        Ok(Self {
            config: snapshot.config,
            dimension: snapshot.dimension,
            centroids: snapshot.centroids,
            cells: snapshot.cells,
            len: snapshot.len,
        })
    }
}

