//! The deterministic tier: the offline floor of the provider layer (ADR-009).
//!
//! Every provider here is **not a model** and makes **no quality claim**:
//!
//! * [`LocalHashEmbedder`] is a deterministic hashing embedding (the classic
//!   hashing trick with FNV-1a, L2-normalised). It exists so the keyword-only
//!   path and the tests have a real, byte-reproducible embedding with no model,
//!   no network and no consent; it carries lexical overlap only, never meaning.
//! * [`PassthroughReranker`] preserves the declaration order with a constant
//!   score — it is the identity of the rerank stage, not a relevance signal.
//! * [`ExtractiveCompleter`] is a template-style floor: it returns a bounded
//!   prefix of the prompt, cut at a sentence boundary, and never generates text.
//! * [`RuleEntityExtractor`] applies two documented lexical rules (quoted spans
//!   and capitalised words that do not open a sentence).

use crate::error::{ProviderError, ProviderResult};
use crate::provider::{
    Completer, Completion, CompletionRequest, EmbedRequest, Embedder, Entity, EntityExtractor,
    ExtractionRequest, RerankRequest, Reranker,
};
use crate::types::{Embedding, ProviderKind, RerankScore};

/// Dimension of the default hashing embedding.
pub const LOCAL_HASH_EMBEDDING_DIM: usize = 256;

/// Name the offline hashing embedder reports.
pub const LOCAL_HASH_EMBEDDER_NAME: &str = "local-hash-offline";

/// Name the passthrough reranker reports.
pub const PASSTHROUGH_RERANKER_NAME: &str = "passthrough";

/// Name the extractive completer reports.
pub const EXTRACTIVE_COMPLETER_NAME: &str = "extractive-floor";

/// Name the rule-based entity extractor reports.
pub const RULE_ENTITY_EXTRACTOR_NAME: &str = "rule-entity";

/// Default output budget of the extractive completer, in tokens.
pub const DEFAULT_COMPLETION_MAX_TOKENS: u32 = 64;

/// Characters accounted per token by the extractive completer.
pub const CHARS_PER_TOKEN: usize = 4;

const FNV_OFFSET_BASIS: u64 = 0xcbf2_9ce4_8422_2325;
const FNV_PRIME: u64 = 0x0000_0100_0000_01b3;
const SIGN_SEED: u64 = 0x9e37_79b9_7f4a_7c15;

/// Deterministic hashing embedder: **not a semantic model**, no quality claim.
///
/// Tokens are lowercased alphanumeric runs. Each token is projected into
/// `dim` dimensions with the hashing trick (FNV-1a picks the coordinate, a
/// second FNV-1a pass picks the sign) and the accumulated vector is
/// L2-normalised. Empty text yields the zero vector. The result is a pure
/// function of the text and the dimension: the same text yields the same bytes
/// on every machine, in every process, forever.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LocalHashEmbedder {
    dim: usize,
}

impl LocalHashEmbedder {
    /// Builds the default embedder ([`LOCAL_HASH_EMBEDDING_DIM`] dimensions).
    #[must_use]
    pub fn new() -> Self {
        Self {
            dim: LOCAL_HASH_EMBEDDING_DIM,
        }
    }

    /// Builds an embedder of an explicit dimension.
    ///
    /// # Errors
    ///
    /// Returns [`ProviderError::InvalidSetting`] for a zero dimension.
    pub fn with_dim(dim: usize) -> ProviderResult<Self> {
        if dim == 0 {
            return Err(ProviderError::InvalidSetting {
                key: "dim".to_string(),
                value: "0".to_string(),
                expected: "a positive dimension",
            });
        }
        Ok(Self { dim })
    }

    /// The embedding dimension.
    #[must_use]
    pub fn dim(&self) -> usize {
        self.dim
    }

    /// Caches the identity of the embedding function.
    #[must_use]
    pub fn fingerprint(&self) -> String {
        format!("{LOCAL_HASH_EMBEDDER_NAME}:v1:dim={}", self.dim)
    }

    fn embed_one(&self, text: &str) -> Embedding {
        let mut accumulator = vec![0.0f64; self.dim];
        for token in tokenize(text) {
            let coordinate = (fnv1a(token.as_bytes(), FNV_OFFSET_BASIS) % self.dim as u64) as usize;
            let sign = if fnv1a(token.as_bytes(), FNV_OFFSET_BASIS ^ SIGN_SEED) & 1 == 0 {
                1.0
            } else {
                -1.0
            };
            accumulator[coordinate] += sign;
        }
        let norm = accumulator
            .iter()
            .map(|value| value * value)
            .sum::<f64>()
            .sqrt();
        if norm == 0.0 {
            return Embedding::new(vec![0.0; self.dim]);
        }
        Embedding::new(
            accumulator
                .iter()
                .map(|value| (value / norm) as f32)
                .collect(),
        )
    }
}

impl Default for LocalHashEmbedder {
    fn default() -> Self {
        Self::new()
    }
}

impl Embedder for LocalHashEmbedder {
    fn kind(&self) -> ProviderKind {
        ProviderKind::Deterministic
    }

    fn name(&self) -> String {
        LOCAL_HASH_EMBEDDER_NAME.to_string()
    }

    fn is_available(&self) -> bool {
        true
    }

    fn embed(&self, request: &EmbedRequest) -> ProviderResult<Vec<Embedding>> {
        // The role is accepted and ignored: there is no instruction to apply
        // and no text is rewritten, so both roles embed the same bytes.
        Ok(request
            .texts
            .iter()
            .map(|text| self.embed_one(text))
            .collect())
    }
}

/// Passthrough reranker: **not a model**, no relevance claim.
///
/// It returns one score per document with the declaration index and the
/// constant score `1.0`, so a stable order-by-score keeps the caller's order
/// exactly as given.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct PassthroughReranker;

impl Reranker for PassthroughReranker {
    fn kind(&self) -> ProviderKind {
        ProviderKind::Deterministic
    }

    fn name(&self) -> String {
        PASSTHROUGH_RERANKER_NAME.to_string()
    }

    fn is_available(&self) -> bool {
        true
    }

    fn rerank(&self, request: &RerankRequest) -> ProviderResult<Vec<RerankScore>> {
        Ok((0..request.documents.len())
            .map(|index| RerankScore::new(index, 1.0))
            .collect())
    }
}

/// Extractive completer: a template-style floor, **not a language model**.
///
/// It returns a prefix of the prompt bounded by `max_tokens * 4` characters
/// (the default budget when none is stated). When the budget cuts the prompt,
/// the result is trimmed back to the last sentence terminator inside it and
/// finishes with `"stop"`; without a terminator the raw cut is returned and
/// finishes with `"length"`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ExtractiveCompleter {
    default_max_tokens: u32,
}

impl ExtractiveCompleter {
    /// Builds the floor with [`DEFAULT_COMPLETION_MAX_TOKENS`].
    #[must_use]
    pub fn new() -> Self {
        Self {
            default_max_tokens: DEFAULT_COMPLETION_MAX_TOKENS,
        }
    }
}

impl Default for ExtractiveCompleter {
    fn default() -> Self {
        Self::new()
    }
}

impl Completer for ExtractiveCompleter {
    fn kind(&self) -> ProviderKind {
        ProviderKind::Deterministic
    }

    fn name(&self) -> String {
        EXTRACTIVE_COMPLETER_NAME.to_string()
    }

    fn is_available(&self) -> bool {
        true
    }

    fn complete(&self, request: &CompletionRequest) -> ProviderResult<Completion> {
        let tokens = request.max_tokens.unwrap_or(self.default_max_tokens) as usize;
        let budget = tokens.saturating_mul(CHARS_PER_TOKEN);
        let characters: Vec<char> = request.prompt.chars().collect();
        if characters.len() <= budget {
            return Ok(Completion {
                text: request.prompt.clone(),
                finish_reason: "stop".to_string(),
            });
        }
        let head: String = characters[..budget].iter().collect();
        match head.rfind(['.', '!', '?', '\n']) {
            Some(end) => Ok(Completion {
                text: head[..=end].to_string(),
                finish_reason: "stop".to_string(),
            }),
            None => Ok(Completion {
                text: head,
                finish_reason: "length".to_string(),
            }),
        }
    }
}

/// Rule-based entity extractor: **not a model**, deterministic lexical rules.
///
/// Two rules, applied in this order: a double-quoted span is an entity with
/// score `1.0`; a capitalised word of at least two characters that does not
/// open a sentence (and does not sit inside a quoted span) is an entity with
/// score `0.5`. Entities are deduplicated by normalised key in first-seen order.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct RuleEntityExtractor;

impl EntityExtractor for RuleEntityExtractor {
    fn kind(&self) -> ProviderKind {
        ProviderKind::Deterministic
    }

    fn name(&self) -> String {
        RULE_ENTITY_EXTRACTOR_NAME.to_string()
    }

    fn is_available(&self) -> bool {
        true
    }

    fn extract(&self, request: &ExtractionRequest) -> ProviderResult<Vec<Entity>> {
        let text = request.text.as_str();
        let mut entities: Vec<Entity> = Vec::new();
        let mut seen: Vec<String> = Vec::new();

        let mut quoted_ranges: Vec<(usize, usize)> = Vec::new();
        let mut open: Option<usize> = None;
        for (index, character) in text.char_indices() {
            if character != '"' {
                continue;
            }
            match open.take() {
                None => open = Some(index + character.len_utf8()),
                Some(start) => {
                    quoted_ranges.push((start, index));
                    let inner = text[start..index].trim();
                    if !inner.is_empty() {
                        push_entity(&mut entities, &mut seen, inner, 1.0);
                    }
                }
            }
        }

        let mut previous_end = 0usize;
        for (position, (word, start, end)) in word_spans(text).into_iter().enumerate() {
            let gap = &text[previous_end..start];
            let opens_sentence = position == 0
                || gap
                    .chars()
                    .any(|character| matches!(character, '.' | '!' | '?' | '\n'));
            let inside_quotes = quoted_ranges
                .iter()
                .any(|(quote_start, quote_end)| start >= *quote_start && end <= *quote_end);
            let characters = word.chars().count();
            let capitalised = characters >= 2
                && word
                    .chars()
                    .next()
                    .is_some_and(|first| first.is_uppercase());
            if capitalised && !opens_sentence && !inside_quotes {
                push_entity(&mut entities, &mut seen, word, 0.5);
            }
            previous_end = end;
        }

        Ok(entities)
    }
}

fn push_entity(entities: &mut Vec<Entity>, seen: &mut Vec<String>, label: &str, score: f64) {
    let key = entity_key(label);
    if key.is_empty() || seen.iter().any(|existing| existing == &key) {
        return;
    }
    seen.push(key.clone());
    entities.push(Entity {
        key,
        label: label.to_string(),
        score,
    });
}

/// Normalised entity key: lowercased, whitespace runs collapsed to one space.
fn entity_key(label: &str) -> String {
    let mut key = String::new();
    let mut pending_space = false;
    for character in label.trim().chars() {
        if character.is_whitespace() {
            pending_space = !key.is_empty();
            continue;
        }
        if pending_space {
            key.push(' ');
            pending_space = false;
        }
        for lower in character.to_lowercase() {
            key.push(lower);
        }
    }
    key
}

/// The alphanumeric runs of `text` with their byte ranges.
fn word_spans(text: &str) -> Vec<(&str, usize, usize)> {
    let mut words = Vec::new();
    let mut start: Option<usize> = None;
    for (index, character) in text.char_indices() {
        if character.is_alphanumeric() {
            if start.is_none() {
                start = Some(index);
            }
        } else if let Some(begin) = start.take() {
            words.push((&text[begin..index], begin, index));
        }
    }
    if let Some(begin) = start {
        words.push((&text[begin..], begin, text.len()));
    }
    words
}

/// Lowercased alphanumeric runs of `text`.
fn tokenize(text: &str) -> Vec<String> {
    let mut tokens = Vec::new();
    let mut current = String::new();
    for character in text.chars() {
        if character.is_alphanumeric() {
            for lower in character.to_lowercase() {
                current.push(lower);
            }
        } else if !current.is_empty() {
            tokens.push(std::mem::take(&mut current));
        }
    }
    if !current.is_empty() {
        tokens.push(current);
    }
    tokens
}

/// FNV-1a over `bytes`, starting from `seed`.
fn fnv1a(bytes: &[u8], seed: u64) -> u64 {
    let mut hash = seed;
    for byte in bytes {
        hash ^= u64::from(*byte);
        hash = hash.wrapping_mul(FNV_PRIME);
    }
    hash
}
