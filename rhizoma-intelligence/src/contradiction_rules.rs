//! Deterministic lexical contradiction rules over `ConflictVerdict`
//! (ADR §6.2, audited `contradiction.py` C1–C5).
//!
//! Pure and dependency-free besides `rhizoma-domain`: no clock, no store, no
//! model. The rules read one claim's *predicate* (`extract_claim_features`) and
//! score an ordered claim pair into the closed domain vocabulary
//! [`ConflictVerdict`] with its [`RuleId`]:
//!
//! | Rule | Condition | Verdict |
//! | --- | --- | --- |
//! | `C3` | different subject, or two different functional slots | `Complementary` |
//! | `C4` | same subject and same asserted value / object | `Duplicate` |
//! | `C1` | same subject and object with one claim negated | `Contradiction` |
//! | `C1` | same subject, differing values, an exclusive quantifier in either | `Contradiction` |
//! | `C2` | same subject, differing values, a change marker in the later claim | `TemporalChange` |
//! | `C5` | no predicate, no subject, or nothing above decides | `Unknown` |
//!
//! **Not a temporal classifier.** `rhizoma-intelligence` must not depend on
//! `rhizoma-temporal` (ADR-003), so no event-time overlap or record-time window
//! is evaluated here: a differing-value pair with no lexical change marker and
//! no exclusive quantifier is `Unknown`, and the bi-temporal classification
//! (disjoint event time → succession, overlapping → contradiction) is composed
//! later by the caller that owns the windows.
//!
//! Tokenisation mirrors the audited `dedup.normalize_tokens`: case-folded,
//! accent-folded `\w+` tokens, so two spellings of one fact compare equal.

use rhizoma_domain::{ConflictVerdict, RelationKind};
use serde::{Deserialize, Serialize};

/// Closed list of functional predicates: two values of one slot cannot both be
/// true for one subject (audited `SLOTS`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum FunctionalSlot {
    /// A reachable endpoint (URL or port).
    Endpoint,
    /// A programming language.
    Language,
    /// A filesystem path.
    Path,
    /// A version literal.
    Version,
}

impl FunctionalSlot {
    /// Every slot.
    pub const ALL: [FunctionalSlot; 4] = [
        FunctionalSlot::Endpoint,
        FunctionalSlot::Language,
        FunctionalSlot::Path,
        FunctionalSlot::Version,
    ];

    /// Closed serialized name.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Endpoint => "endpoint",
            Self::Language => "language",
            Self::Path => "path",
            Self::Version => "version",
        }
    }
}

/// Rule that produced a verdict (`C1`..`C5` of the audited table).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum RuleId {
    /// Same subject and object with opposite polarity, or exclusivity over
    /// differing values.
    C1,
    /// Differing values with a lexical change marker in the later claim.
    C2,
    /// Different subject or different functional slot.
    C3,
    /// Same subject and same asserted value.
    C4,
    /// Not enough lexical evidence to decide.
    C5,
}

impl RuleId {
    /// Every rule id, in order.
    pub const ALL: [RuleId; 5] = [RuleId::C1, RuleId::C2, RuleId::C3, RuleId::C4, RuleId::C5];

    /// Closed serialized name.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::C1 => "C1",
            Self::C2 => "C2",
            Self::C3 => "C3",
            Self::C4 => "C4",
            Self::C5 => "C5",
        }
    }
}

/// The lexically read predicate of one claim (audited `Predicate`).
///
/// Every text field is lowercase, accent-folded tokens, so two spellings of one
/// fact compare equal.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ClaimFeatures {
    /// The predicate verb cue that split subject from object.
    pub cue: String,
    /// Entity phrase the claim is about (everything before the cue, with
    /// function words, negations, exclusive quantifiers and change markers
    /// removed).
    pub subject_key: Vec<String>,
    /// Functional slot the claim asserts, when it normalises to one.
    pub slot: Option<FunctionalSlot>,
    /// The slot's value.
    pub value: Vec<String>,
    /// Object phrase after the cue, bounded to six tokens.
    pub obj: Vec<String>,
    /// Whether the claim contains a negation.
    pub negated: bool,
    /// Whether the claim contains an exclusive quantifier.
    pub exclusive: bool,
    /// First change marker in the claim, when present.
    pub change_marker: Option<String>,
}

/// The verdict for one ordered claim pair, with its rule and edge reading.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PairVerdict {
    /// Closed conflict verdict.
    pub verdict: ConflictVerdict,
    /// Rule that produced the verdict.
    pub rule_id: RuleId,
    /// `1.0` exactly when the verdict binds state (an invalidation may be
    /// recorded), `0.0` otherwise (audited `VERDICT_WEIGHTS`); this is not a
    /// calibrated confidence.
    pub weight: f64,
    /// Relation kind the verdict records, when it records one.
    pub relation: Option<RelationKind>,
    /// Secondary reading that never votes (`Complementary` for a temporal
    /// change).
    pub secondary: Option<ConflictVerdict>,
}

impl PairVerdict {
    /// Whether the verdict may close the earlier claim's window.
    pub fn is_binding(&self) -> bool {
        self.weight > 0.0
    }
}

// ---------------------------------------------------------------------------
// Closed vocabularies of the rules (audited `contradiction.py`)
// ---------------------------------------------------------------------------

/// Function words: never part of a subject or an object phrase.
const STOPWORDS: &[&str] = &[
    "a", "al", "algo", "and", "an", "are", "as", "at", "be", "by", "con", "de", "del", "el",
    "en", "es", "esta", "este", "esto", "estos", "estas", "for", "from", "fue", "ha", "habia",
    "han", "has", "he", "in", "is", "its", "la", "las", "lo", "los", "mi", "mis", "of",
    "o", "on", "or", "para", "per", "por", "que", "se", "ser", "son", "su", "sus", "the",
    "to", "un", "una", "unos", "unas", "was", "were", "with", "y", "ya",
];

/// C1's second half: one claim asserts and the other denies the same predicate.
const NEGATIONS: &[&str] = &["no", "nunca", "tampoco", "jamas", "ni", "never", "not"];

/// C1's first half: an exclusive quantifier makes two values mutually exclusive.
const EXCLUSIVE_MARKERS: &[&str] = &[
    "solo",
    "solamente",
    "unicamente",
    "exclusivamente",
    "only",
    "exclusively",
];

/// C2: a completed transition, which turns a value difference into a change.
const CHANGE_MARKERS: &[&str] = &[
    "ahora",
    "actualmente",
    "cambio",
    "cambiado",
    "changed",
    "currently",
    "migracion",
    "migrado",
    "migrar",
    "migrated",
    "migro",
    "moved",
    "now",
    "nueva",
    "nuevo",
    "pasado",
    "switched",
    "ya",
];

/// The closed verb list that marks where the predicate starts.
const VERB_CUES: &[&str] = &[
    "apunta",
    "changed",
    "codifica",
    "corre",
    "cambio",
    "deploya",
    "deploys",
    "despliega",
    "ejecuta",
    "escribe",
    "expose",
    "expone",
    "fija",
    "guarda",
    "instala",
    "migra",
    "migrado",
    "migrated",
    "migro",
    "moved",
    "programa",
    "programs",
    "punto",
    "reside",
    "runs",
    "switched",
    "tiene",
    "trabaja",
    "usa",
    "uses",
    "utiliza",
    "vive",
    "works",
    "writes",
];

/// The closed language list: a token outside it never invents a slot value.
const LANGUAGE_VALUES: &[&str] = &[
    "bash",
    "c",
    "csharp",
    "css",
    "dart",
    "elixir",
    "erlang",
    "go",
    "haskell",
    "html",
    "java",
    "javascript",
    "julia",
    "kotlin",
    "lua",
    "perl",
    "php",
    "python",
    "r",
    "ruby",
    "rust",
    "scala",
    "sql",
    "swift",
    "typescript",
    "zig",
];

fn in_vocabulary(vocabulary: &[&str], token: &str) -> bool {
    vocabulary.contains(&token)
}

/// What never belongs to a subject phrase: function words plus the three signal
/// vocabularies, so a negation or a marker cannot make two subjects differ.
fn is_subject_dropped(token: &str) -> bool {
    in_vocabulary(STOPWORDS, token)
        || in_vocabulary(NEGATIONS, token)
        || in_vocabulary(EXCLUSIVE_MARKERS, token)
        || in_vocabulary(CHANGE_MARKERS, token)
}

// ---------------------------------------------------------------------------
// Tokenisation and accent folding
// ---------------------------------------------------------------------------

/// NFKD-equivalent Latin accent folding to the base letter.
///
/// Rust's standard library does no Unicode decomposition and this crate has no
/// external dependencies beyond `rhizoma-domain`, so the precomposed accented
/// Latin letters are folded with an explicit table. Letters that NFKD does not
/// decompose (`ø`, `ł`, `ð`, `þ`, `ß`) are deliberately left untouched.
fn fold_char(character: char) -> char {
    match character {
        'á' | 'à' | 'â' | 'ä' | 'ã' | 'å' | 'ā' | 'ă' | 'ą' => 'a',
        'Á' | 'À' | 'Â' | 'Ä' | 'Ã' | 'Å' | 'Ā' | 'Ă' | 'Ą' => 'A',
        'é' | 'è' | 'ê' | 'ë' | 'ē' | 'ĕ' | 'ė' | 'ę' | 'ě' => 'e',
        'É' | 'È' | 'Ê' | 'Ë' | 'Ē' | 'Ĕ' | 'Ė' | 'Ę' | 'Ě' => 'E',
        'í' | 'ì' | 'î' | 'ï' | 'ĩ' | 'ī' | 'ĭ' | 'į' => 'i',
        'Í' | 'Ì' | 'Î' | 'Ï' | 'Ĩ' | 'Ī' | 'Ĭ' | 'Į' => 'I',
        'ó' | 'ò' | 'ô' | 'ö' | 'õ' | 'ō' | 'ŏ' | 'ő' => 'o',
        'Ó' | 'Ò' | 'Ô' | 'Ö' | 'Õ' | 'Ō' | 'Ŏ' | 'Ő' => 'O',
        'ú' | 'ù' | 'û' | 'ü' | 'ũ' | 'ū' | 'ŭ' | 'ů' | 'ű' | 'ų' => 'u',
        'Ú' | 'Ù' | 'Û' | 'Ü' | 'Ũ' | 'Ū' | 'Ŭ' | 'Ů' | 'Ű' | 'Ų' => 'U',
        'ñ' => 'n',
        'Ñ' => 'N',
        'ç' | 'ć' | 'č' | 'ĉ' | 'ċ' => 'c',
        'Ç' | 'Ć' | 'Č' | 'Ĉ' | 'Ċ' => 'C',
        'ý' | 'ÿ' | 'ŷ' => 'y',
        'Ý' | 'Ÿ' | 'Ŷ' => 'Y',
        'ž' | 'ź' | 'ż' => 'z',
        'Ž' | 'Ź' | 'Ż' => 'Z',
        'š' | 'ś' | 'ŝ' | 'ş' => 's',
        'Š' | 'Ś' | 'Ŝ' | 'Ş' => 'S',
        'ř' => 'r',
        'Ř' => 'R',
        'ť' => 't',
        'Ť' => 'T',
        'ď' => 'd',
        'Ď' => 'D',
        'ň' | 'ń' => 'n',
        'Ň' | 'Ń' => 'N',
        'ğ' => 'g',
        'Ğ' => 'G',
        other => other,
    }
}

/// Case-folded, accent-folded `\w+` tokens of `text`; empty for empty text.
pub fn normalize_tokens(text: &str) -> Vec<String> {
    let mut tokens = Vec::new();
    let mut current = String::new();
    for character in text.chars() {
        let folded = fold_char(character);
        let lowered = folded.to_lowercase().next().unwrap_or(folded);
        if lowered.is_alphanumeric() || lowered == '_' {
            current.push(lowered);
        } else if !current.is_empty() {
            tokens.push(std::mem::take(&mut current));
        }
    }
    if !current.is_empty() {
        tokens.push(current);
    }
    tokens
}

// ---------------------------------------------------------------------------
// Slot reading (fixed precedence: endpoint, path, version, port, language)
// ---------------------------------------------------------------------------

fn is_endpoint_char(character: char) -> bool {
    !(character.is_whitespace()
        || matches!(character, ',' | ';' | '"' | '\'' | '`' | ')' | ']'))
}

fn find_endpoint(lowered: &str) -> Option<String> {
    for (start, _) in lowered.match_indices("http") {
        let rest = &lowered[start..];
        let scheme = if rest.starts_with("https://") {
            "https://"
        } else if rest.starts_with("http://") {
            "http://"
        } else {
            continue;
        };
        let value: String = rest[scheme.len()..]
            .chars()
            .take_while(|character| is_endpoint_char(*character))
            .collect();
        let trimmed = value.trim_end_matches(['.', ',', ';']);
        if !trimmed.is_empty() {
            return Some(format!("{scheme}{trimmed}"));
        }
    }
    None
}

fn is_path_char(character: char) -> bool {
    character.is_alphanumeric() || matches!(character, '_' | '.' | '-' | '/')
}

fn find_path(lowered: &str) -> Option<String> {
    let characters: Vec<char> = lowered.chars().collect();
    let mut start = 0;
    while start < characters.len() {
        let mut slash = start;
        if characters[slash] == '~' && characters.get(slash + 1) == Some(&'/') {
            slash += 1;
        } else if characters[slash] == '.'
            && characters.get(slash + 1) == Some(&'.')
            && characters.get(slash + 2) == Some(&'/')
        {
            slash += 2;
        } else if characters[slash] == '.' && characters.get(slash + 1) == Some(&'/') {
            slash += 1;
        }
        if characters.get(slash) == Some(&'/') {
            let mut end = slash + 1;
            while end < characters.len() && is_path_char(characters[end]) {
                end += 1;
            }
            if end > slash + 1 {
                let raw: String = characters[start..end].iter().collect();
                let trimmed = raw.trim_end_matches(['.', ',', ';']);
                if !trimmed.is_empty() {
                    return Some(trimmed.to_string());
                }
            }
        }
        start += 1;
    }
    None
}

fn is_version_token(token: &str) -> bool {
    let body = token.strip_prefix('v').unwrap_or(token);
    let mut parts = body.split('.');
    let first = parts.next().unwrap_or("");
    if first.is_empty() || !first.chars().all(|character| character.is_ascii_digit()) {
        return false;
    }
    let mut dotted = 0;
    for part in parts {
        if part.is_empty() || !part.chars().all(|character| character.is_ascii_digit()) {
            return false;
        }
        dotted += 1;
    }
    dotted >= 1
}

fn is_port_token(token: &str) -> bool {
    (2..=5).contains(&token.len()) && token.chars().all(|character| character.is_ascii_digit())
}

fn read_slot(
    text: &str,
    tokens: &[String],
    cue_index: usize,
) -> (Option<FunctionalSlot>, Vec<String>) {
    let lowered = text.to_lowercase();
    if let Some(value) = find_endpoint(&lowered) {
        return (Some(FunctionalSlot::Endpoint), vec![value]);
    }
    if let Some(value) = find_path(&lowered) {
        return (Some(FunctionalSlot::Path), vec![value]);
    }
    let after = &tokens[cue_index + 1..];
    for token in after {
        if is_version_token(token) {
            return (
                Some(FunctionalSlot::Version),
                vec![token.trim_start_matches('v').to_string()],
            );
        }
    }
    if tokens.iter().any(|token| token == "version") {
        for token in after {
            if !token.is_empty() && token.chars().all(|character| character.is_ascii_digit()) {
                return (Some(FunctionalSlot::Version), vec![token.clone()]);
            }
        }
    }
    if tokens
        .iter()
        .any(|token| token == "puerto" || token == "port" || token == "endpoint")
    {
        for token in after {
            if is_port_token(token) {
                return (Some(FunctionalSlot::Endpoint), vec![token.clone()]);
            }
        }
    }
    for token in after {
        if in_vocabulary(LANGUAGE_VALUES, token) {
            return (Some(FunctionalSlot::Language), vec![token.clone()]);
        }
    }
    (None, Vec::new())
}

// ---------------------------------------------------------------------------
// Feature extraction and verdicts
// ---------------------------------------------------------------------------

/// Reads `text` as a predicate, or `None` when it does not normalise (empty
/// text, or a text with no verb from the closed cue list).
pub fn extract_claim_features(text: &str) -> Option<ClaimFeatures> {
    let tokens = normalize_tokens(text);
    if tokens.is_empty() {
        return None;
    }
    let cue_index = tokens
        .iter()
        .position(|token| in_vocabulary(VERB_CUES, token))?;
    let subject_key = tokens[..cue_index]
        .iter()
        .filter(|token| !is_subject_dropped(token))
        .cloned()
        .collect();
    let obj = tokens[cue_index + 1..]
        .iter()
        .filter(|token| {
            !in_vocabulary(STOPWORDS, token) && !in_vocabulary(NEGATIONS, token)
        })
        .take(6)
        .cloned()
        .collect();
    let negated = tokens.iter().any(|token| in_vocabulary(NEGATIONS, token));
    let exclusive = tokens
        .iter()
        .any(|token| in_vocabulary(EXCLUSIVE_MARKERS, token));
    let change_marker = tokens
        .iter()
        .find(|token| in_vocabulary(CHANGE_MARKERS, token))
        .cloned();
    let (slot, value) = read_slot(text, &tokens, cue_index);
    Some(ClaimFeatures {
        cue: tokens[cue_index].clone(),
        subject_key,
        slot,
        value,
        obj,
        negated,
        exclusive,
        change_marker,
    })
}

fn verdict_entry(verdict: ConflictVerdict, rule_id: RuleId) -> PairVerdict {
    let binding = matches!(
        verdict,
        ConflictVerdict::Contradiction | ConflictVerdict::TemporalChange
    );
    let relation = match verdict {
        ConflictVerdict::Contradiction => Some(RelationKind::Contradicts),
        ConflictVerdict::TemporalChange => Some(RelationKind::Supersedes),
        _ => None,
    };
    PairVerdict {
        verdict,
        rule_id,
        weight: if binding { 1.0 } else { 0.0 },
        relation,
        secondary: (verdict == ConflictVerdict::TemporalChange)
            .then_some(ConflictVerdict::Complementary),
    }
}

/// C1/C2/C5 for two differing values under one predicate key.
///
/// Order is fixed and part of the contract: a change marker in the later claim
/// says the transition happened; an exclusive quantifier in either says the two
/// values cannot both hold. Nothing else is decidable lexically: the temporal
/// windows that would turn a bare value difference into a succession are read
/// by the caller that owns them (`rhizoma-temporal`), never here (ADR-003).
fn verdict_for_differing(earlier: &ClaimFeatures, later: &ClaimFeatures) -> PairVerdict {
    if later.change_marker.is_some() {
        return verdict_entry(ConflictVerdict::TemporalChange, RuleId::C2);
    }
    if earlier.exclusive || later.exclusive {
        return verdict_entry(ConflictVerdict::Contradiction, RuleId::C1);
    }
    verdict_entry(ConflictVerdict::Unknown, RuleId::C5)
}

fn read_verdict(earlier: &ClaimFeatures, later: &ClaimFeatures) -> PairVerdict {
    if earlier.subject_key.is_empty() {
        return verdict_entry(ConflictVerdict::Unknown, RuleId::C5);
    }
    if earlier.subject_key != later.subject_key {
        return verdict_entry(ConflictVerdict::Complementary, RuleId::C3);
    }
    match (earlier.slot, later.slot) {
        (Some(subject_slot), Some(other_slot)) if subject_slot != other_slot => {
            return verdict_entry(ConflictVerdict::Complementary, RuleId::C3);
        }
        (Some(_), None) | (None, Some(_)) => {
            return verdict_entry(ConflictVerdict::Unknown, RuleId::C5);
        }
        _ => {}
    }
    if earlier.slot.is_some() && !earlier.value.is_empty() && !later.value.is_empty() {
        if earlier.value == later.value {
            return verdict_entry(ConflictVerdict::Duplicate, RuleId::C4);
        }
        return verdict_for_differing(earlier, later);
    }
    if !earlier.obj.is_empty() && earlier.obj == later.obj {
        if earlier.negated != later.negated {
            return verdict_entry(ConflictVerdict::Contradiction, RuleId::C1);
        }
        return verdict_entry(ConflictVerdict::Duplicate, RuleId::C4);
    }
    verdict_for_differing(earlier, later)
}

/// Scores an ordered pair of read claims into the closed verdict vocabulary.
pub fn classify_pair(earlier: &ClaimFeatures, later: &ClaimFeatures) -> PairVerdict {
    read_verdict(earlier, later)
}

/// Reads and scores two claim texts; a text that does not normalise yields
/// `Unknown` (`C5`).
pub fn classify_texts(earlier_text: &str, later_text: &str) -> PairVerdict {
    match (
        extract_claim_features(earlier_text),
        extract_claim_features(later_text),
    ) {
        (Some(earlier), Some(later)) => classify_pair(&earlier, &later),
        _ => verdict_entry(ConflictVerdict::Unknown, RuleId::C5),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn folding_keeps_letters_that_nfkd_does_not_decompose() {
        assert_eq!(fold_char('ñ'), 'n');
        assert_eq!(fold_char('Á'), 'A');
        assert_eq!(fold_char('ø'), 'ø');
        assert_eq!(fold_char('ß'), 'ß');
    }

    #[test]
    fn tokens_keep_underscores_and_split_on_punctuation() {
        assert_eq!(
            normalize_tokens("a_b c/d, e"),
            vec!["a_b", "c", "d", "e"]
        );
    }

    #[test]
    fn a_version_token_needs_a_dotted_numeric_body() {
        assert!(is_version_token("v1.2"));
        assert!(is_version_token("1.2.3"));
        assert!(!is_version_token("1"));
        assert!(!is_version_token("v1"));
        assert!(!is_version_token("version"));
        assert!(!is_version_token("1.a"));
    }

    #[test]
    fn paths_are_read_with_their_optional_prefix() {
        assert_eq!(find_path("open ./x/y.py."), Some("./x/y.py".to_string()));
        assert_eq!(find_path("open ~/z.txt"), Some("~/z.txt".to_string()));
        assert_eq!(find_path("open ../a/b"), Some("../a/b".to_string()));
        assert_eq!(find_path("there is no path here"), None);
    }

    #[test]
    fn endpoints_require_a_scheme_and_a_body() {
        assert_eq!(
            find_endpoint("at http://host:80/v1."),
            Some("http://host:80/v1".to_string())
        );
        assert_eq!(find_endpoint("at https:// ."), None);
        assert_eq!(find_endpoint("no endpoint"), None);
    }
}
