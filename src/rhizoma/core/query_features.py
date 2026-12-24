"""Deterministic query features: the signals the retrieval plan decides on.

Spec: odd/tasks/advanced-retrieval.md, T12 (P1-11); the extractor table is
docs/architecture-evolution/ADAPTIVE_RETRIEVAL.md §2 and the five reference
queries whose mapping is frozen as a test are §3. The rules that consume these
features live in ``src/gating.py`` (T6): this module only *describes* a query, it
never decides.

Everything here is regex and word counting over the query itself:

* no network, no provider, no model, no LLM, no cache, no clock, no environment;
* the same query always yields the same ``QueryFeatures``, in the same process
  and in the next one (``ANALYZER_VERSION`` travels with the result so a change
  of rules can be told apart from a change of corpus);
* cost is microseconds, next to an embed/rerank round-trip measured in hundreds
  of milliseconds.

Accents are folded before any cue is matched, so ``configuración`` and
``configuracion`` are the same words, and ``es``/"está" are the same token. The
tokeniser is ``dedup.normalize_tokens`` rather than a second copy: the dedup
stage already owns "what a word is", and two different answers would make the
analyser and the dedup disagree about the same text.

Two deliberate narrowings, both pinned by tests because either one changes which
rule fires:

1. **A plain upper-case acronym is not an identifier.** ``API`` in "configurar la
   API key" is prose; ``NAN_API_KEY`` is a code-shaped token. Only
   separator-bearing forms (``SCREAMING_SNAKE``, ``snake_case``, ``dotted.path``,
   ``--flag``) count, which is what makes §3 row 1 decide ``R5`` and row 2 decide
   ``R1``.
2. **A relational question also counts as paraphrase intent.** "utilizan",
   "comparten", "mismo", "relacionad*" are not literal term lookups, so they push
   ``paraphrase_score`` up as well as filling ``relational_cues``. That is why §3
   row 4 falls to ``R5`` when no graph provider exists, which is the only path
   this build can execute (``R3`` has no store to expand over).
"""

import re
import unicodedata
from dataclasses import dataclass
from typing import Any, Optional, Tuple

from rhizoma.core.dedup import normalize_tokens

# The analyser's version. A change to any vocabulary, threshold or extractor
# below is a different analyser, and a decision recorded under one must not be
# compared with one recorded under the other.
ANALYZER_VERSION = "1"

# Query classes, in the precedence order ``query_class`` resolves them.
QUERY_CLASSES: Tuple[str, ...] = (
    "unknown",
    "lexical",
    "temporal",
    "relational",
    "paraphrase",
    "conceptual",
)

# Candidate-count bands. A band, never a promise: the first stage is an OR of at
# most eight LIKE terms, so only the CandidateExpansion strategy (R4) widens the
# pool itself.
CANDIDATE_BANDS: Tuple[str, ...] = ("low", "medium", "high")

# Function words that carry no retrieval signal. Folded (no accents) and
# deliberately short: this is the analyser's own vocabulary, not
# ``sources.candidates``' narrower SQL term filter nor the private stopword set
# of ``contradiction``, because those two answer a different question (which
# terms to put in a LIKE, which tokens may belong to a predicate).
_STOPWORDS = frozenset(
    {
        "a", "al", "algo", "and", "an", "are", "as", "at", "be", "by", "con",
        "de", "del", "el", "en", "es", "esta", "estan", "este", "esto", "estos",
        "estas", "for", "from", "fue", "ha", "han", "has", "he", "in", "is",
        "its", "la", "las", "lo", "los", "me", "mi", "mis", "of", "o", "on",
        "or", "para", "per", "por", "que", "se", "ser", "son", "su", "sus",
        "the", "to", "un", "una", "unos", "unas", "was", "were", "with", "y",
        "ya",
    }
)

# Code-shaped tokens. Separators are the signal: an acronym without one is a
# word. Ordered so a longer form wins before a shorter one can double-count.
_IDENTIFIER_PATTERNS: Tuple[str, ...] = (
    r"(?<![\w.-])--[A-Za-z0-9][A-Za-z0-9_-]*",           # --dry-run
    r"\b[A-Z][A-Z0-9]*(?:_[A-Z0-9]+)+\b",                 # NAN_API_KEY
    r"\b[a-z][a-z0-9]*(?:_[a-z0-9]+)+\b",                 # snake_case_token
    r"\b[a-zA-Z_][A-Za-z0-9_]*(?:\.[A-Za-z_][A-Za-z0-9_]+)+\b",  # config.yaml
)

_QUOTED_PATTERNS: Tuple[str, ...] = (
    r'"([^"]+)"',
    r"“([^”]+)”",
    r"`([^`]+)`",
)

# Definition intent: the "what does X mean / what is X / explain X" family. A
# bare "definida" is deliberately absent — "¿dónde está definida NAN_API_KEY?" is
# a *location* question and must stay lexical (§3 row 2).
#
# A marker is a regex fragment: a bare word must match as a whole word, and a stem
# carries its own `\w*` ("ultim", "relacionad") so it can also match the plural.
_DEFINITION_MARKERS: Tuple[str, ...] = (
    r"significa\w*", r"que es", r"en que consiste", r"para que sirve",
    r"como funciona", r"explica\w*", r"definicion\w*", r"concepto de",
)

# Non-literal intent: a relational or paraphrastic verb. Both this and
# ``_RELATIONAL_MARKERS`` see the same words; the class takes the relational
# branch first, the score takes both (see narrowing 2 in the module docstring).
_PARAPHRASE_MARKERS: Tuple[str, ...] = (
    r"utilizan", r"utiliza", r"usan", r"usa", r"comparten", r"comparte",
    r"mismo", r"misma", r"parecid\w*", r"similar\w*", r"equivalente\w*",
)

# §2's temporal row: "desde", "antes de", "últim*", months, years.
_TEMPORAL_MARKERS: Tuple[str, ...] = (
    r"desde", r"antes de", r"despues de", r"ultim\w*", r"reciente\w*",
    r"hoy", r"ayer", r"este mes", r"esta semana",
    r"enero", r"febrero", r"marzo", r"abril", r"mayo", r"junio", r"julio",
    r"agosto", r"septiembre", r"setiembre", r"octubre", r"noviembre",
    r"diciembre",
)

# §2's relational row.
_RELATIONAL_MARKERS: Tuple[str, ...] = (
    r"utilizan", r"utiliza", r"comparten", r"comparte", r"relacionad\w*",
    r"mismo", r"misma", r"parecid\w*",
)

# §2's breadth row.
_BREADTH_MARKERS: Tuple[str, ...] = (
    r"todos", r"todas", r"cada", r"enumera\w*", r"lista\w*",
)

_YEAR_RE = re.compile(r"\b(?:19|20)\d{2}\b")


@dataclass(frozen=True)
class QueryFeatures:
    """What one query says about how it should be retrieved.

    Frozen and serialisable: the same query has to describe itself the same way
    twice, or a decision is not reproducible. Every tuple is in query order and
    free of duplicates.
    """

    query: str
    normalized: str
    n_terms: int
    has_identifier: bool
    identifiers: Tuple[str, ...]
    has_quoted_term: bool
    quoted_terms: Tuple[str, ...]
    paraphrase_score: float
    temporal_cues: Tuple[str, ...]
    relational_cues: Tuple[str, ...]
    breadth_cues: Tuple[str, ...]
    ambiguity: float
    expected_candidate_count: str
    query_class: str
    analyzer_version: str


def _fold(text: str) -> str:
    """Lower-cased, accent-folded text; ``""`` for anything that is not a string."""
    if not isinstance(text, str):
        return ""
    folded = unicodedata.normalize("NFKD", text)
    return "".join(char for char in folded if not unicodedata.combining(char)).lower()


def _matches(pattern: str, text: str) -> Tuple[str, ...]:
    """Distinct matches of *pattern*, in text order."""
    seen = set()
    out = []
    for match in re.finditer(pattern, text):
        value = match.group(0)
        if value not in seen:
            seen.add(value)
            out.append(value)
    return tuple(out)


def _cues_in_order(markers: Tuple[str, ...], folded: str) -> Tuple[str, ...]:
    """The matched cue texts of *folded*, in query order and without duplicates.

    One alternation, longest marker first, so a stem can never double-count with
    the shorter word it contains ("usan" is one cue, not "usan" plus "usa").
    The whole-word guard is on both sides: "cada" must not fire inside "cadena".
    """
    if not markers or not folded:
        return ()
    ordered = sorted(markers, key=len, reverse=True)
    pattern = r"(?<!\w)(?:" + "|".join(ordered) + r")(?!\w)"
    seen = set()
    out = []
    for match in re.finditer(pattern, folded):
        value = match.group(0)
        if value not in seen:
            seen.add(value)
            out.append(value)
    return tuple(out)


def _quote_values(text: str) -> Tuple[str, ...]:
    values = []
    seen = set()
    for pattern in _QUOTED_PATTERNS:
        for match in re.finditer(pattern, text):
            value = match.group(1).strip()
            if value and value not in seen:
                seen.add(value)
                values.append(value)
    return tuple(values)


def _paraphrase_score(definition_cues: Tuple[str, ...], paraphrase_cues: Tuple[str, ...]) -> float:
    """How far the query asks for meaning rather than a literal term.

    One cue is already enough to mean "this is not a term lookup", which is why
    the floor is the plan's own definition threshold (0.6) and every extra cue
    adds 0.2, capped at 1.0. No cue means 0.0 — a scale with no invented baseline.
    """
    cues = len(definition_cues) + len(paraphrase_cues)
    if cues == 0:
        return 0.0
    return min(1.0, round(0.6 + 0.2 * (cues - 1), 2))


def _candidate_band(
    n_terms: int,
    has_identifier: bool,
    has_quoted_term: bool,
    breadth_cues: Tuple[str, ...],
) -> str:
    """The expected pool width, from the shape of the query.

    An identifier or a quoted term is a narrow ask; a breadth cue ("todos",
    "cada", "enumera") or a long query is a wide one. Anything else is the
    middle. This is the document's §2 band, and it promises nothing: with this
    route only ``CandidateExpansion`` widens the pool.
    """
    if has_identifier or has_quoted_term or n_terms <= 1:
        return "low"
    if breadth_cues or n_terms >= 5:
        return "high"
    return "medium"


def _query_class(
    n_terms: int,
    has_identifier: bool,
    has_quoted_term: bool,
    temporal_cues: Tuple[str, ...],
    relational_cues: Tuple[str, ...],
    paraphrase_score: float,
) -> str:
    """The query's class, in the precedence the report uses.

    ``unknown`` for nothing to route; then the literal classes, then the two
    meaning-seeking ones, then ``conceptual`` as the floor. The order is the
    rule table's own order of intent, so a class never contradicts the rule that
    fires for it.
    """
    if n_terms == 0:
        return "unknown"
    if has_identifier or has_quoted_term:
        return "lexical"
    if temporal_cues:
        return "temporal"
    if relational_cues:
        return "relational"
    if paraphrase_score >= 0.6:
        return "paraphrase"
    return "conceptual"


def _ambiguity(n_terms: int, has_identifier: bool, paraphrase_score: float) -> float:
    """Signals in conflict, or nothing to route at all.

    Two cases, both of which make a decision worth less: a query with no usable
    term (``R6``'s threshold is 0.5, so this one always fires), and a literal code
    token wrapped in a definition question — the one query where "is this a
    lookup or a concept?" has no answer from the text alone.
    """
    if n_terms == 0:
        return 1.0
    if has_identifier and paraphrase_score >= 0.6:
        return 0.5
    return 0.0


def analyze(query: Optional[Any]) -> QueryFeatures:
    """The deterministic features of *query*.

    Never raises for anything a caller can pass: a non-string or an empty query
    is a query with no terms and maximum ambiguity, which is a decision too
    (``R6``), not an error.
    """
    text = query if isinstance(query, str) else ""
    folded = _fold(text)
    tokens = normalize_tokens(text)
    terms = []
    seen = set()
    for token in tokens:
        if len(token) < 2 or token in _STOPWORDS or token in seen:
            continue
        seen.add(token)
        terms.append(token)

    identifiers = _matches("|".join(f"(?:{p})" for p in _IDENTIFIER_PATTERNS), text)
    quoted_terms = _quote_values(text)
    definition_cues = _cues_in_order(_DEFINITION_MARKERS, folded)
    paraphrase_cues = _cues_in_order(_PARAPHRASE_MARKERS, folded)
    temporal_cues = _cues_in_order(_TEMPORAL_MARKERS, folded) + tuple(_YEAR_RE.findall(folded))
    relational_cues = _cues_in_order(_RELATIONAL_MARKERS, folded)
    breadth_cues = _cues_in_order(_BREADTH_MARKERS, folded)

    has_identifier = bool(identifiers)
    has_quoted_term = bool(quoted_terms)
    paraphrase_score = _paraphrase_score(definition_cues, paraphrase_cues)
    n_terms = len(terms)

    return QueryFeatures(
        query=text,
        normalized=" ".join(tokens),
        n_terms=n_terms,
        has_identifier=has_identifier,
        identifiers=identifiers,
        has_quoted_term=has_quoted_term,
        quoted_terms=quoted_terms,
        paraphrase_score=paraphrase_score,
        temporal_cues=tuple(temporal_cues),
        relational_cues=relational_cues,
        breadth_cues=breadth_cues,
        ambiguity=_ambiguity(n_terms, has_identifier, paraphrase_score),
        expected_candidate_count=_candidate_band(
            n_terms, has_identifier, has_quoted_term, breadth_cues
        ),
        query_class=_query_class(
            n_terms,
            has_identifier,
            has_quoted_term,
            temporal_cues,
            relational_cues,
            paraphrase_score,
        ),
        analyzer_version=ANALYZER_VERSION,
    )
