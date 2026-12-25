//! Deterministic near-duplicate collapse shared with the audited Python rule
//! (`src/rhizoma/core/dedup.py`): accent-folded tokenization, 3-token
//! shingles, BLAKE2b MinHash signatures, banded LSH proposals and an explicit
//! Jaccard decision at threshold 0.8 with transitive closure.
//!
//! Pure and deterministic: no clock, no randomness, no I/O. The migration
//! pipeline marks superseded members as `Superseded` records (never deletes)
//! with a `superseded_by` provenance marker.

use std::collections::{BTreeMap, BTreeSet};

use super::hash::blake2b;

/// Default Jaccard threshold (`DEFAULT_DEDUP_THRESHOLD`).
pub(crate) const DEFAULT_DEDUP_THRESHOLD: f64 = 0.8;
/// Number of MinHash families (`DEFAULT_NUM_HASHES`).
pub(crate) const DEFAULT_NUM_HASHES: usize = 64;
/// Tokens per shingle window (`DEFAULT_SHINGLE_SIZE`).
pub(crate) const DEFAULT_SHINGLE_SIZE: usize = 3;

/// Folds one lowercased character to its accent-free Latin base (the common
/// Latin-1 / Latin Extended-A subset of Python's NFKD + combining-mark fold).
fn fold_char(character: char) -> Option<&'static str> {
    Some(match character {
        'à' | 'á' | 'â' | 'ã' | 'ä' | 'å' | 'ā' | 'ă' | 'ą' => "a",
        'ç' | 'ć' | 'ĉ' | 'ċ' | 'č' => "c",
        'ď' | 'đ' => "d",
        'è' | 'é' | 'ê' | 'ë' | 'ē' | 'ĕ' | 'ė' | 'ę' | 'ě' => "e",
        'ĝ' | 'ğ' | 'ġ' | 'ģ' => "g",
        'ĥ' | 'ħ' => "h",
        'ì' | 'í' | 'î' | 'ï' | 'ĩ' | 'ī' | 'ĭ' | 'į' | 'ı' => "i",
        'ĵ' => "j",
        'ķ' => "k",
        'ĺ' | 'ļ' | 'ľ' | 'ŀ' | 'ł' => "l",
        'ñ' | 'ń' | 'ņ' | 'ň' => "n",
        'ò' | 'ó' | 'ô' | 'õ' | 'ö' | 'ø' | 'ō' | 'ŏ' | 'ő' => "o",
        'ŕ' | 'ŗ' | 'ř' => "r",
        'ś' | 'ŝ' | 'ş' | 'š' => "s",
        'ţ' | 'ť' | 'ŧ' => "t",
        'ù' | 'ú' | 'û' | 'ü' | 'ũ' | 'ū' | 'ŭ' | 'ů' | 'ű' | 'ų' => "u",
        'ŵ' => "w",
        'ý' | 'ÿ' | 'ŷ' => "y",
        'ź' | 'ż' | 'ž' => "z",
        _ => return None,
    })
}

fn is_combining_mark(character: char) -> bool {
    matches!(character as u32, 0x0300..=0x036f | 0x1ab0..=0x1aff | 0x1dc0..=0x1dff | 0x20d0..=0x20ff | 0xfe20..=0xfe2f)
}

/// Lower-cased, accent-folded tokens (the audited `normalize_tokens` rule).
pub(crate) fn normalize_tokens(text: &str) -> Vec<String> {
    let mut tokens = Vec::new();
    let mut current = String::new();
    for raw in text.chars() {
        let lowered: String = raw.to_lowercase().collect();
        for character in lowered.chars() {
            if is_combining_mark(character) {
                continue;
            }
            if let Some(folded) = fold_char(character) {
                current.push_str(folded);
                continue;
            }
            if character.is_alphanumeric() || character == '_' {
                current.push(character);
            } else if !current.is_empty() {
                tokens.push(std::mem::take(&mut current));
            }
        }
    }
    if !current.is_empty() {
        tokens.push(current);
    }
    tokens
}

/// Overlapping token windows of `size` tokens (`shingles`).
pub(crate) fn shingles(tokens: &[String], size: usize) -> BTreeSet<String> {
    if tokens.len() < size {
        return tokens.iter().cloned().collect();
    }
    let mut out = BTreeSet::new();
    for start in 0..=tokens.len() - size {
        out.insert(tokens[start..start + size].join(" "));
    }
    out
}

/// Jaccard similarity in `[0, 1]`; an empty side yields `0.0`.
pub(crate) fn jaccard(left: &BTreeSet<String>, right: &BTreeSet<String>) -> f64 {
    if left.is_empty() || right.is_empty() {
        return 0.0;
    }
    let intersection = left.intersection(right).count() as f64;
    let union = left.union(right).count() as f64;
    if union == 0.0 {
        0.0
    } else {
        intersection / union
    }
}

/// BLAKE2b MinHash signature of a shingle set (the audited `minhash` rule).
pub(crate) fn minhash(shingle_set: &BTreeSet<String>, num_hashes: usize) -> Vec<u64> {
    if shingle_set.is_empty() {
        return Vec::new();
    }
    let mut signature = Vec::with_capacity(num_hashes);
    for family in 0..num_hashes {
        let prefix = format!("dedup-minhash:{family}:");
        let mut minimum = u64::MAX;
        for item in shingle_set {
            let mut data = Vec::with_capacity(prefix.len() + item.len());
            data.extend_from_slice(prefix.as_bytes());
            data.extend_from_slice(item.as_bytes());
            let digest = blake2b(&data, 8);
            let value = u64::from_be_bytes([
                digest[0], digest[1], digest[2], digest[3], digest[4], digest[5], digest[6],
                digest[7],
            ]);
            if value < minimum {
                minimum = value;
            }
        }
        signature.push(minimum);
    }
    signature
}

fn rows_for_threshold(threshold: f64, num_hashes: usize) -> usize {
    if threshold >= 1.0 {
        return 1;
    }
    let ratio = 0.5_f64.ln() / threshold.ln();
    let rows = ratio.floor() as usize;
    rows.clamp(1, num_hashes.max(1))
}

struct ShingleData {
    shingles: BTreeSet<String>,
    signature: Vec<u64>,
}

impl ShingleData {
    fn from_content(content: &str) -> Self {
        let tokens = normalize_tokens(content);
        let shingle_set = shingles(&tokens, DEFAULT_SHINGLE_SIZE);
        let signature = minhash(&shingle_set, DEFAULT_NUM_HASHES);
        Self {
            shingles: shingle_set,
            signature,
        }
    }
}

/// Connected duplication groups of the given contents (indices into the
/// input). The groups match `dedup.find_duplicates` at the default threshold
/// (0.8) with 64 MinHash families and 3-token shingles; each group carries its
/// members sorted by arrival index and every member's Jaccard against the
/// caller-selected survivor is recomputed by [`similarity_between`].
pub(crate) fn duplicate_groups(contents: &[String]) -> Vec<Vec<usize>> {
    let count = contents.len();
    if count < 2 {
        return Vec::new();
    }
    let data: Vec<ShingleData> = contents
        .iter()
        .map(|content| ShingleData::from_content(content))
        .collect();

    let rows = rows_for_threshold(DEFAULT_DEDUP_THRESHOLD, DEFAULT_NUM_HASHES);
    let bands = (DEFAULT_NUM_HASHES / rows).max(1);
    let mut buckets: BTreeMap<(usize, Vec<u64>), Vec<usize>> = BTreeMap::new();
    for (index, entry) in data.iter().enumerate() {
        if entry.signature.is_empty() {
            continue;
        }
        for band in 0..bands {
            let start = band * rows;
            let end = (start + rows).min(entry.signature.len());
            if start >= entry.signature.len() {
                continue;
            }
            let key = (band, entry.signature[start..end].to_vec());
            buckets.entry(key).or_default().push(index);
        }
    }

    let mut proposed: BTreeSet<(usize, usize)> = BTreeSet::new();
    for members in buckets.values() {
        for (left_position, &left) in members.iter().enumerate() {
            for &right in &members[left_position + 1..] {
                let pair = if left < right { (left, right) } else { (right, left) };
                proposed.insert(pair);
            }
        }
    }

    let verified: Vec<(usize, usize)> = proposed
        .into_iter()
        .filter(|&(left, right)| {
            jaccard(&data[left].shingles, &data[right].shingles) >= DEFAULT_DEDUP_THRESHOLD
        })
        .collect();

    let mut parent: Vec<usize> = (0..count).collect();
    fn find(parent: &mut [usize], mut node: usize) -> usize {
        while parent[node] != node {
            parent[node] = parent[parent[node]];
            node = parent[node];
        }
        node
    }
    for (left, right) in verified {
        let left_root = find(&mut parent, left);
        let right_root = find(&mut parent, right);
        if left_root != right_root {
            let (low, high) = if left_root < right_root {
                (left_root, right_root)
            } else {
                (right_root, left_root)
            };
            parent[high] = low;
        }
    }

    let mut by_root: BTreeMap<usize, Vec<usize>> = BTreeMap::new();
    for index in 0..count {
        let root = find(&mut parent, index);
        by_root.entry(root).or_default().push(index);
    }
    let mut groups: Vec<Vec<usize>> = by_root
        .into_values()
        .filter(|members| members.len() >= 2)
        .collect();
    groups.sort_by_key(|members| members[0]);
    groups
}

/// Jaccard similarity between two contents under the audited dedup rule.
pub(crate) fn similarity_between(left: &str, right: &str) -> f64 {
    let left_shingles = shingles(&normalize_tokens(left), DEFAULT_SHINGLE_SIZE);
    let right_shingles = shingles(&normalize_tokens(right), DEFAULT_SHINGLE_SIZE);
    jaccard(&left_shingles, &right_shingles)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tokenization_folds_accents_and_punctuation_like_python() {
        assert_eq!(
            normalize_tokens("Configuración del servidor, ¡reinicia_la caché!"),
            vec![
                "configuracion",
                "del",
                "servidor",
                "reinicia_la",
                "cache"
            ]
        );
        assert_eq!(normalize_tokens(""), Vec::<String>::new());
    }

    #[test]
    fn jaccard_and_groups_match_the_recorded_python_similarity() {
        let left = "the cache restarts the server on monday morning because the config changed";
        let right =
            "the cache restarts the server on monday morning because the config changed today";
        let similarity = similarity_between(left, right);
        assert!(
            (similarity - 0.9090909090909091).abs() < 1e-12,
            "got {similarity}"
        );
        let contents = vec![
            left.to_string(),
            "unrelated completely different note".to_string(),
            right.to_string(),
        ];
        assert_eq!(duplicate_groups(&contents), vec![vec![0, 2]]);
    }

    #[test]
    fn accent_only_difference_collapses_as_a_duplicate() {
        let contents = vec![
            "Configuracion del servidor reinicia la cache en el arranque".to_string(),
            "Configuración del servidor reinicia la caché en el arranque".to_string(),
        ];
        assert_eq!(duplicate_groups(&contents), vec![vec![0, 1]]);
        assert_eq!(similarity_between(&contents[0], &contents[1]), 1.0);
    }
}
