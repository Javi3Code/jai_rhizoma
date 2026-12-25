//! Deterministic query analysis: the signals the retrieval plan decides on.
//!
//! Step-for-step port of the audited `src/rhizoma/core/query_features.py`
//! analyser (`[Verificado]`): regex and word counting over the query itself, no
//! network, no provider, no model, no cache, no clock, no environment. The same
//! query always yields the same [`QueryFeatures`].
//!
//! Two additive extensions over the audited version 1 extractor are part of this
//! port (analyzer version [`ANALYZER_VERSION`] = `"2"`):
//!
//! * [`QueryFeatures::episodic_cues`] — session/event recall markers
//!   (`cuando`, `sesion`, `conversacion`, `hablamos`, `episodio`, `reunion`,
//!   `ocurrio`, `session`, `happened`), so the router can select the episodic
//!   strategy;
//! * [`QueryFeatures::intent_cues`] — prospective/commitment markers (`debo`,
//!   `tengo que`, `pendiente`, `tarea`, `compromiso`, `proximo`, `recordatorio`,
//!   `intencion`, `objetivo`, `must`, `should`, `pending`, `remind`), so the
//!   router can select the intent strategy.
//!
//! Every version-1 field (`n_terms`, `has_identifier`, `identifiers`,
//! `has_quoted_term`, `quoted_terms`, `paraphrase_score`, `temporal_cues`,
//! `relational_cues`, `breadth_cues`, `ambiguity`, `expected_candidate_count`,
//! `query_class`, `normalized`) keeps the audited semantics verbatim; the
//! reference queries of `docs/architecture-evolution/ADAPTIVE_RETRIEVAL.md` §3
//! are pinned as tests.
//!
//! Accents are folded before any cue is matched, so `configuración` and
//! `configuracion` are the same word. The tokenizer is the lexical layer's own
//! [`rhizoma_index::tokenize`], which lowercases, folds Latin diacritics and
//! keeps Unicode alphanumeric runs plus `_` (the audited Python
//! `dedup._WORD = r"\w+"` word class): one answer to "what is a word".

use serde::{Deserialize, Serialize};

/// Version of the analyser. A change to any vocabulary, threshold or extractor
/// below is a different analyser, and a decision recorded under one must not be
/// compared with one recorded under the other.
pub const ANALYZER_VERSION: &str = "2";

/// Threshold at which a paraphrase score counts as a definition intent.
pub const PARAPHRASE_DEFINITION_MIN: f64 = 0.6;

/// Function words that carry no retrieval signal (the audited `_STOPWORDS`).
const STOPWORDS: &[&str] = &[
    "a", "al", "algo", "and", "an", "are", "as", "at", "be", "by", "con", "de", "del", "el", "en",
    "es", "esta", "estan", "este", "esto", "estos", "estas", "for", "from", "fue", "ha", "han",
    "has", "he", "in", "is", "its", "la", "las", "lo", "los", "me", "mi", "mis", "of", "o", "on",
    "or", "para", "per", "por", "que", "se", "ser", "son", "su", "sus", "the", "to", "un", "una",
    "unos", "unas", "was", "were", "with", "y", "ya",
];

/// Definition intent markers ("what does X mean / what is X / explain X"). A
/// bare `definida` is deliberately absent: "¿dónde está definida NAN_API_KEY?"
/// is a location question and stays lexical.
const DEFINITION_MARKERS: &[&str] = &[
    "significa*",
    "que es",
    "en que consiste",
    "para que sirve",
    "como funciona",
    "explica*",
    "definicion*",
    "concepto de",
];

/// Non-literal intent markers (relational or paraphrastic verbs).
const PARAPHRASE_MARKERS: &[&str] = &[
    "utilizan",
    "utiliza",
    "usan",
    "usa",
    "comparten",
    "comparte",
    "mismo",
    "misma",
    "parecid*",
    "similar*",
    "equivalente*",
];

/// Temporal cues: "desde", "antes de", "últim*", months, years.
const TEMPORAL_MARKERS: &[&str] = &[
    "desde",
    "antes de",
    "despues de",
    "ultim*",
    "reciente*",
    "hoy",
    "ayer",
    "este mes",
    "esta semana",
    "enero",
    "febrero",
    "marzo",
    "abril",
    "mayo",
    "junio",
    "julio",
    "agosto",
    "septiembre",
    "setiembre",
    "octubre",
    "noviembre",
    "diciembre",
];

/// Relational cues.
const RELATIONAL_MARKERS: &[&str] = &[
    "utilizan",
    "utiliza",
    "comparten",
    "comparte",
    "relacionad*",
    "mismo",
    "misma",
    "parecid*",
];

/// Breadth cues.
const BREADTH_MARKERS: &[&str] = &["todos", "todas", "cada", "enumera*", "lista*"];

/// Additive (version 2) episodic recall cues.
const EPISODIC_MARKERS: &[&str] = &[
    "cuando",
    "sesion",
    "sesiones",
    "conversacion",
    "conversacion*",
    "hablamos",
    "episodio",
    "reunion",
    "ocurrio",
    "session",
    "happened",
];

/// Additive (version 2) intent/prospective recall cues.
const INTENT_MARKERS: &[&str] = &[
    "debo",
    "tengo que",
    "pendiente",
    "pendientes",
    "tarea",
    "tareas",
    "compromiso",
    "compromisos",
    "proximo",
    "proximamente",
    "recordatorio",
    "intencion",
    "objetivo",
    "must",
    "should",
    "pending",
    "remind",
];

/// Query classes, in the precedence order [`QueryClass`] resolves them.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum QueryClass {
    /// Nothing to route.
    Unknown,
    /// Literal lookup: identifier or quoted term.
    Lexical,
    /// Time-anchored question.
    Temporal,
    /// Relational question.
    Relational,
    /// Meaning-seeking question.
    Paraphrase,
    /// Conceptual floor, no literal or cue signal.
    Conceptual,
}

impl QueryClass {
    /// Closed serialized name (the audited Python string).
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Unknown => "unknown",
            Self::Lexical => "lexical",
            Self::Temporal => "temporal",
            Self::Relational => "relational",
            Self::Paraphrase => "paraphrase",
            Self::Conceptual => "conceptual",
        }
    }
}

/// Candidate-count band: the expected pool width, from the shape of the query.
/// A band, never a promise.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CandidateBand {
    /// An identifier, a quoted term, or a single useful term.
    Low,
    /// Anything else.
    Medium,
    /// A breadth cue or a long query.
    High,
}

impl CandidateBand {
    /// Closed serialized name (the audited Python string).
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Low => "low",
            Self::Medium => "medium",
            Self::High => "high",
        }
    }
}

/// What one query says about how it should be retrieved.
///
/// Frozen and serializable: the same query describes itself the same way twice.
/// Every vector is in query order and free of duplicates.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct QueryFeatures {
    /// The query text verbatim.
    pub query: String,
    /// Folded, lowercased tokens joined by single spaces.
    pub normalized: String,
    /// Useful terms after stopword and length filtering.
    pub n_terms: usize,
    /// Whether the query carries a code-shaped identifier.
    pub has_identifier: bool,
    /// The identifiers found, in query order.
    pub identifiers: Vec<String>,
    /// Whether the query carries a quoted or backticked term.
    pub has_quoted_term: bool,
    /// The quoted terms found, in query order.
    pub quoted_terms: Vec<String>,
    /// How far the query asks for meaning rather than a literal term (`0.0`–`1.0`).
    pub paraphrase_score: f64,
    /// Temporal cues, in query order.
    pub temporal_cues: Vec<String>,
    /// Relational cues, in query order.
    pub relational_cues: Vec<String>,
    /// Breadth cues, in query order.
    pub breadth_cues: Vec<String>,
    /// Episodic recall cues (additive analyser version 2).
    pub episodic_cues: Vec<String>,
    /// Intent recall cues (additive analyser version 2).
    pub intent_cues: Vec<String>,
    /// Signals in conflict, or nothing to route (`0.0`–`1.0`).
    pub ambiguity: f64,
    /// Expected candidate band.
    pub expected_candidate_count: CandidateBand,
    /// Resolved query class.
    pub query_class: QueryClass,
    /// Analyser version that produced these features.
    pub analyzer_version: String,
}

impl QueryFeatures {
    /// True when the query carries nothing at all to route on.
    pub fn is_empty(&self) -> bool {
        self.n_terms == 0 && self.identifiers.is_empty() && self.quoted_terms.is_empty()
    }
}

/// The deterministic features of `query`; a blank query is a decision too
/// (maximum ambiguity), never an error.
pub fn analyze(query: &str) -> QueryFeatures {
    let tokens = rhizoma_index::tokenize(query);
    let normalized = tokens.join(" ");

    let mut terms: Vec<String> = Vec::new();
    for token in &tokens {
        if token.chars().count() < 2
            || STOPWORDS.contains(&token.as_str())
            || terms.iter().any(|seen| seen == token)
        {
            continue;
        }
        terms.push(token.clone());
    }

    let identifiers = scan_identifiers(query);
    let quoted_terms = scan_quoted(query);
    let definition_cues = cues_in_order(DEFINITION_MARKERS, &tokens);
    let paraphrase_cues = cues_in_order(PARAPHRASE_MARKERS, &tokens);
    let mut temporal_cues = cues_in_order(TEMPORAL_MARKERS, &tokens);
    for year in scan_years(&tokens) {
        if !temporal_cues.contains(&year) {
            temporal_cues.push(year);
        }
    }
    let relational_cues = cues_in_order(RELATIONAL_MARKERS, &tokens);
    let breadth_cues = cues_in_order(BREADTH_MARKERS, &tokens);
    let episodic_cues = cues_in_order(EPISODIC_MARKERS, &tokens);
    let intent_cues = cues_in_order(INTENT_MARKERS, &tokens);

    let has_identifier = !identifiers.is_empty();
    let has_quoted_term = !quoted_terms.is_empty();
    let paraphrase_score = paraphrase_score(&definition_cues, &paraphrase_cues);
    let n_terms = terms.len();
    let candidate_band = candidate_band(n_terms, has_identifier, has_quoted_term, &breadth_cues);
    let query_class = query_class(
        n_terms,
        has_identifier,
        has_quoted_term,
        &temporal_cues,
        &relational_cues,
        paraphrase_score,
    );

    QueryFeatures {
        query: query.to_string(),
        normalized,
        n_terms,
        has_identifier,
        identifiers,
        has_quoted_term,
        quoted_terms,
        paraphrase_score,
        temporal_cues,
        relational_cues,
        breadth_cues,
        episodic_cues,
        intent_cues,
        ambiguity: ambiguity(n_terms, has_identifier, paraphrase_score),
        expected_candidate_count: candidate_band,
        query_class,
        analyzer_version: ANALYZER_VERSION.to_string(),
    }
}

/// `0.6` for one cue and `+0.2` per extra cue, capped at `1.0`; `0.0` with no
/// cue (no invented baseline). Rounded to two decimals like the audited rule.
fn paraphrase_score(definition_cues: &[String], paraphrase_cues: &[String]) -> f64 {
    let cues = definition_cues.len() + paraphrase_cues.len();
    if cues == 0 {
        return 0.0;
    }
    let raw = PARAPHRASE_DEFINITION_MIN + 0.2 * (cues - 1) as f64;
    let rounded = (raw * 100.0).round() / 100.0;
    rounded.min(1.0)
}

fn candidate_band(
    n_terms: usize,
    has_identifier: bool,
    has_quoted_term: bool,
    breadth_cues: &[String],
) -> CandidateBand {
    if has_identifier || has_quoted_term || n_terms <= 1 {
        return CandidateBand::Low;
    }
    if !breadth_cues.is_empty() || n_terms >= 5 {
        return CandidateBand::High;
    }
    CandidateBand::Medium
}

fn query_class(
    n_terms: usize,
    has_identifier: bool,
    has_quoted_term: bool,
    temporal_cues: &[String],
    relational_cues: &[String],
    paraphrase_score: f64,
) -> QueryClass {
    if n_terms == 0 {
        return QueryClass::Unknown;
    }
    if has_identifier || has_quoted_term {
        return QueryClass::Lexical;
    }
    if !temporal_cues.is_empty() {
        return QueryClass::Temporal;
    }
    if !relational_cues.is_empty() {
        return QueryClass::Relational;
    }
    if paraphrase_score >= PARAPHRASE_DEFINITION_MIN {
        return QueryClass::Paraphrase;
    }
    QueryClass::Conceptual
}

fn ambiguity(n_terms: usize, has_identifier: bool, paraphrase_score: f64) -> f64 {
    if n_terms == 0 {
        return 1.0;
    }
    if has_identifier && paraphrase_score >= PARAPHRASE_DEFINITION_MIN {
        return 0.5;
    }
    0.0
}

/// The matched cue texts of the folded token stream, in query order and without
/// duplicates.
///
/// A marker is one or more folded words; a trailing `*` marks a stem that
/// matches any token starting with it (`ultim*` matches `ultima`). Matching is
/// whole-token, so `cada` never fires inside `cadena`, and longest-marker-first
/// at each position, so a stem never double-counts with a shorter word it
/// contains.
fn cues_in_order(markers: &[&str], tokens: &[String]) -> Vec<String> {
    if markers.is_empty() || tokens.is_empty() {
        return Vec::new();
    }
    let mut ordered: Vec<Vec<&str>> = markers
        .iter()
        .map(|marker| marker.split(' ').collect())
        .collect();
    ordered.sort_by_key(|marker| std::cmp::Reverse(marker.len()));
    let mut out: Vec<String> = Vec::new();
    let mut index = 0;
    while index < tokens.len() {
        let mut matched: Option<(usize, String)> = None;
        for parts in &ordered {
            if let Some(len) = match_marker(parts, &tokens[index..]) {
                let text = tokens[index..index + len].join(" ");
                matched = Some((len, text));
                break;
            }
        }
        match matched {
            Some((len, text)) => {
                if !out.contains(&text) {
                    out.push(text);
                }
                index += len;
            }
            None => index += 1,
        }
    }
    out
}

/// Token length matched by one marker at the start of `window`, if any.
fn match_marker(parts: &[&str], window: &[String]) -> Option<usize> {
    if parts.is_empty() || window.len() < parts.len() {
        return None;
    }
    for (offset, part) in parts.iter().enumerate() {
        let token = window[offset].as_str();
        let is_last = offset + 1 == parts.len();
        let ok = match part.strip_suffix('*') {
            Some(stem) if is_last => token.starts_with(stem),
            Some(_) => false,
            None => token == *part,
        };
        if !ok {
            return None;
        }
    }
    Some(parts.len())
}

/// Four-digit years in `1900..=2099` as whole tokens.
fn scan_years(tokens: &[String]) -> Vec<String> {
    let mut years = Vec::new();
    for token in tokens {
        let is_year = token.len() == 4
            && token.chars().all(|ch| ch.is_ascii_digit())
            && (token.starts_with("19") || token.starts_with("20"));
        if is_year && !years.contains(token) {
            years.push(token.clone());
        }
    }
    years
}

/// Code-shaped identifiers, in the audited alternative order: `--flag`,
/// `SCREAMING_SNAKE`, `snake_case`, `dotted.path`.
///
/// A plain upper-case acronym is not an identifier: only separator-bearing
/// forms count, which is what keeps "¿Dónde está definida NAN_API_KEY?" lexical
/// and leaves "configurar la API key" as prose.
fn scan_identifiers(text: &str) -> Vec<String> {
    let mut identifiers: Vec<String> = Vec::new();
    for run in identifier_runs(text) {
        let candidate = run.trim_end_matches(['.', '-']);
        if candidate.is_empty() {
            continue;
        }
        if is_identifier(candidate) && !identifiers.iter().any(|seen| seen == candidate) {
            identifiers.push(candidate.to_string());
        }
    }
    identifiers
}

/// Maximal runs of identifier-shaped characters (`[A-Za-z0-9_.-]`).
fn identifier_runs(text: &str) -> Vec<&str> {
    let mut runs = Vec::new();
    let mut start: Option<usize> = None;
    for (offset, ch) in text.char_indices() {
        let in_run = ch.is_ascii_alphanumeric() || ch == '_' || ch == '.' || ch == '-';
        match (in_run, start) {
            (true, None) => start = Some(offset),
            (false, Some(from)) => {
                runs.push(&text[from..offset]);
                start = None;
            }
            _ => {}
        }
    }
    if let Some(from) = start {
        runs.push(&text[from..]);
    }
    runs
}

/// Whether one run matches any of the audited identifier patterns.
fn is_identifier(run: &str) -> bool {
    if let Some(flag) = run.strip_prefix("--") {
        let mut chars = flag.chars();
        if let Some(first) = chars.next() {
            if first.is_ascii_alphanumeric()
                && chars.all(|ch| ch.is_ascii_alphanumeric() || ch == '_' || ch == '-')
            {
                return true;
            }
        }
    }
    let screaming = run.contains('_') && snake_like(run, true);
    let snake = run.contains('_') && snake_like(run, false);
    let dotted = run.contains('.') && dotted_like(run);
    screaming || snake || dotted
}

/// `SCREAMING_SNAKE` (`upper_case`) or `snake_case` (`lower_case`) shape.
fn snake_like(run: &str, upper: bool) -> bool {
    let segments: Vec<&str> = run.split('_').collect();
    if segments.len() < 2 {
        return false;
    }
    let first = segments[0].chars().next();
    match first {
        Some(ch) if upper && ch.is_ascii_uppercase() => {}
        Some(ch) if !upper && ch.is_ascii_lowercase() => {}
        _ => return false,
    }
    segments.iter().all(|segment| {
        !segment.is_empty()
            && segment.chars().all(|ch| {
                if upper {
                    ch.is_ascii_uppercase() || ch.is_ascii_digit()
                } else {
                    ch.is_ascii_lowercase() || ch.is_ascii_digit()
                }
            })
    })
}

/// `dotted.path` shape: at least two segments, each an identifier word.
fn dotted_like(run: &str) -> bool {
    let segments: Vec<&str> = run.split('.').collect();
    if segments.len() < 2 {
        return false;
    }
    segments.iter().all(|segment| {
        let mut chars = segment.chars();
        match chars.next() {
            Some(first) if first.is_ascii_alphabetic() || first == '_' => {}
            _ => return false,
        }
        chars.all(|ch| ch.is_ascii_alphanumeric() || ch == '_')
    })
}

/// Quoted or backticked terms, in the audited delimiter order.
fn scan_quoted(text: &str) -> Vec<String> {
    let mut values: Vec<String> = Vec::new();
    for (open, close) in [('"', '"'), ('“', '”'), ('`', '`')] {
        let mut rest = text;
        while let Some(from) = rest.find(open) {
            let after = &rest[from + open.len_utf8()..];
            match after.find(close) {
                Some(to) => {
                    let value = after[..to].trim();
                    if !value.is_empty() && !values.iter().any(|seen| seen == value) {
                        values.push(value.to_string());
                    }
                    rest = &after[to + close.len_utf8()..];
                }
                None => break,
            }
        }
    }
    values
}
