"""Multilingual corpus bench (consolidation-guarantees T12 / S10 executable portion).

S10 asks for a "Corpus natural de varios idiomas y tamaños". The real-data
portion stays blocked (T8: it needs a multilingual natural corpus that lives
outside the repo); this is the executable portion -- an INSTRUMENT that
measures the Engram-bound path over a multilingual synthetic corpus with
hand-crafted queries, and states its own limits honestly.

What is measured. The same public ``EngramSource.candidates`` runs over the
same synthetic store twice -- once with the ``RHIZOMA_ENGRAM_BOUND`` knob ON
(the opt-in indexed bound) and once OFF (the shipped LIKE OR-join) -- over an
own-scenario synthetic memory corpus (a fictional product team's notes:
deploys, incidents, runbooks, meetings, in four languages) with hand-crafted
queries in English, Spanish, French and German, at two corpus sizes. Per
language and size the report gives:

1. Full-set equality. Both arms run with ``top_k`` above the corpus size, so
   the compared lists are the complete match sets. The bound must decline or
   match -- never lose results: every query must be byte-equal on every
   language and size, or the run fails (exit 1).
2. Latency, both arms: p50/p95/mean per language and size.
3. The decline rate: how many queries the bound declines per language. The
   bound's token space is lowercase ASCII alphanumerics, so accented and
   cross-script query terms ("cómo", "déploiement", "Überblick", "café")
   decline at the term gate, and terms that are proper substrings of indexed
   tokens ("dep" vs "deployed", "latenc" vs "latency") decline at the
   substring gate. Cross-script queries are expected to decline more than
   English; the report states the measured rate per language, honestly.

Honest limits (part of the instrument, not a footnote). The queries are
HAND-CRAFTED, not a natural corpus. The corpus is SYNTHETIC (own scenario),
not real memory data. The sample is SMALL (a few dozen queries, a few hundred
to a thousand rows). Nothing here is a universal-equivalence claim: it is a
measurement of this instrument's corpus and query mix, and the real-data
portion of S10 stays blocked on T8.

Determinism. The corpus and the queries are seeded and repeatable: the same
seed produces the same rows, the same equality verdicts and the same decline
counts. Latency is a machine measurement and varies run to run; it is
reported as p50/p95 and never claimed as a stable figure. The timed loop runs
with the cyclic GC disabled (restored after it on every exit), the same
posture ``natural_corpus_bench`` and ``ann_onoff_bench`` take.

Output: JSON on stdout (or ``--out``), stable sorted keys. Exit 0 when the
full-set-equality check passes on every language and size; 1 when it fails;
2 on a bad argument. Offline: stdlib only, no API key, no network, no
``~/.engram``.

Run: ``.venv/bin/python bench/multilingual_corpus_bench.py``
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import platform
import random
import sqlite3
import statistics
import sys
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

BENCH_DIR = Path(__file__).resolve().parent
REPO_ROOT = BENCH_DIR.parent

# The module under test lives flat in src/.
sys.path.insert(0, str(REPO_ROOT / "src"))

from sources import ENGRAM_BOUND_ENV, EngramSource  # noqa: E402

# The four languages of the instrument: English, Spanish, French, German.
LANGUAGES = ("en", "es", "fr", "de")

DEFAULT_SEED = 20261223
DEFAULT_SIZES = (240, 960)
DEFAULT_TOP_K = 1_000_000  # above any corpus size here: compare FULL match sets

# The epoch the corpus's recency starts at; one second apart per row, so the
# store's ordering has no ties (the bound's exactness contract covers
# tie-free pools; the synthetic store is built tie-free by construction).
_BASE_EPOCH = 1_700_000_000

# --- the own-scenario synthetic corpus -------------------------------------
# A fictional product team's memory: deploys, incidents, config changes,
# runbooks, meetings and travel notes, written in four languages. The slot
# vocabulary is fixed; the seeded generator picks the language rotation, the
# template and the slots per row, so the same seed always builds the same
# corpus. Accented words (producción, déploiement, Größe, ...) are part of the
# corpus on purpose: they are the cross-script material the bound's ASCII
# token space cannot represent, which is what makes the decline rate a real
# measurement instead of a formality.
SYSTEMS = ("atlas", "beacon", "cipher", "delta", "ember", "forge", "zephyr", "quill")
SERVICES = ("auth", "billing", "search", "gateway", "storage", "notify")
PEOPLE = ("Ana", "Luis", "Mei", "Omar", "Sofia", "Piotr", "Hans", "Chloe")
PORTS = (8080, 8443, 9000, 9090)
NUMBERS = (3, 7, 12, 25, 40)

# language -> list of (title template, content template).
TEMPLATES: Dict[str, List[Tuple[str, str]]] = {
    "en": [
        ("Deployed {system} to production",
         "Deployed {system} to production on port {port} after the review with {person}."),
        ("Incident report: {system} latency",
         "Incident report: {system} latency spike after release {num}; the rollback took {num} minutes."),
        ("Meeting notes: {service} migration",
         "Meeting notes with {person} about the {service} migration to the new gateway."),
        ("Config change: {system} timeout",
         "Config change: raised the {system} timeout to {num} seconds on the gateway."),
        ("Runbook: {service} encryption keys",
         "Runbook for rotating the {service} encryption keys every {num} days."),
        ("Café runbook",
         "The café runbook for {service} lives in the shared folder next to the incident report."),
    ],
    "es": [
        ("Desplegamos {system} en el servidor",
         "Desplegamos {system} en el servidor principal con el puerto {port}."),
        ("Informe de incidente: latencia de {system}",
         "Informe de incidente: la latencia de {system} subió después de la versión {num}."),
        ("Notas de migración de {service}",
         "Notas de la migración de {service} acordadas con {person}."),
        ("Manual de claves de cifrado",
         "Manual para rotar las claves de cifrado de {service} cada {num} días."),
        ("Puerto de {system} actualizado",
         "El puerto de {system} ahora es {port} en el servidor de pruebas."),
        ("Réplica de la base de datos",
         "La réplica de la base de datos de {system} está lista para producción."),
    ],
    "fr": [
        ("Déploiement de {system} en production",
         "Déploiement de {system} en production sur le port {port}."),
        ("Rapport d'incident : latence de {system}",
         "Rapport d'incident : pic de latence de {system} après la version {num}."),
        ("Compte rendu : migration de {service}",
         "Compte rendu de la réunion avec {person} sur la migration de {service}."),
        ("Procédure : clés de chiffrement de {service}",
         "Procédure pour tourner les clés de chiffrement de {service} chaque {num} jours."),
        ("Changement de configuration : délai",
         "Changement de configuration : le délai de {system} est maintenant {num} secondes."),
        ("Grande revue de {service}",
         "Grande revue de {service} planifiée avec {person} après la production."),
    ],
    "de": [
        ("{system} in Produktion deployt",
         "{system} wurde auf Port {port} in Produktion deployt."),
        ("Incident-Bericht: Latenzspitze von {system}",
         "Incident-Bericht: Latenzspitze von {system} nach Release {num}."),
        ("Meeting-Notizen: Migration von {service}",
         "Meeting-Notizen mit {person} über die Migration von {service}."),
        ("Konfiguration: Timeout erhöht",
         "Konfiguration: Timeout auf {num} Sekunden erhöht."),
        ("Leitfaden: Verschlüsselung von {service}",
         "Leitfaden zum Rotieren der Verschlüsselungsschlüssel von {service}."),
        ("Größe der Datenbank",
         "Die Größe der Datenbank von {system} wurde geprüft."),
    ],
}

# --- the hand-crafted queries ------------------------------------------------
# Ten queries per language, hand-crafted (NOT a natural corpus -- an honest
# limit of this instrument). Each language mixes three kinds:
#   * whole-token queries whose terms are indexed tokens (the bound engages
#     and must return the full match set byte-identically),
#   * cross-script queries with accented terms the bound's ASCII token space
#     cannot represent (the term gate declines them),
#   * substring queries whose terms are proper substrings of indexed tokens
#     ("dep" vs "deployed", "latenc" vs "latency") -- the substring gate
#     declines them, because the bound is token-exact while the SQL path is a
#     substring scan.
# The decline counts below are the measured expectation, not a guarantee: the
# bench reports what it observes, and the substring queries only decline where
# the corpus actually holds the parent token.
#
# One measured property shaped this query set: the substring gate is
# corpus-wide, so a whole-token query in one language can decline because a
# token of ANOTHER language holds it as a proper substring (observed while
# building this instrument: "incident" declines on the ES token "incidente",
# "port" on the FR/EN tokens "rapport"/"report"). The hand-crafted queries
# avoid those accidental collisions so each language's decline mix reflects
# its own script properties (term gate) and the deliberate substring cases,
# and the cross-language effect is documented here rather than hidden in the
# numbers.
QUERIES: Dict[str, List[str]] = {
    "en": [
        "atlas deployed production",
        "latency spike beacon",
        "meeting notes migration",
        "timeout seconds atlas",
        "runbook encryption keys",
        "deployed",
        "gateway storage keys",
        "café runbook for ana",          # term gate: "café" is not ASCII
        "dep",                            # substring gate: "dep" in "deployed"
        "latenc",                         # substring gate: "latenc" in "latency"
    ],
    "es": [
        "desplegamos atlas servidor",
        "informe incidente latencia",
        "notas auth gateway",
        "manual claves cifrado",
        "puerto atlas servidor",
        "informe latencia beacon",
        "¿cómo se despliega el servicio atlas?",   # term gate: "cómo"
        "réplica de la base de datos lista",       # term gate: "réplica"
        "desplega",                                # substring gate: in "desplegamos"
        "latenci",                                 # substring gate: in "latencia"
    ],
    "fr": [
        "atlas production revue",
        "latence pic beacon",
        "compte rendu migration",
        "procedure chiffrement gateway",
        "changement de configuration",
        "chiffrement latence gateway",
        "Déploiement de atlas en production",      # term gate: "déploiement"
        "réunion avec hans demain",                # term gate: "réunion"
        "après-midi revue atlas",                  # term gate: "aprèsmidi"
        "latenc",                                  # substring gate: in "latence"
    ],
    "de": [
        "atlas produktion deployt",
        "latenzspitze release",
        "meeting notizen migration",
        "konfiguration timeout sekunden",
        "leitfaden atlas",
        "bericht notizen",
        "Überblick über die Migration von atlas",  # term gate: "überblick"
        "Größe der datenbank prüfung",             # term gate: "größe"
        "latenz",                                  # substring gate: in "latenzspitze"
        "notiz",                                   # substring gate: in "notizen"
    ],
}


def _iso(seconds: int) -> str:
    moment = datetime.fromtimestamp(_BASE_EPOCH + seconds, tz=timezone.utc)
    return moment.strftime("%Y-%m-%dT%H:%M:%SZ")


def build_corpus_rows(size: int, seed: int = DEFAULT_SEED) -> List[Tuple[int, str, str, str]]:
    """The synthetic multilingual corpus: ``(id, title, content, created_at)`` rows.

    Deterministic given the seed: the language rotation is round-robin (every
    language gets an equal share), the template and the slots are drawn from
    the seeded RNG, and ``created_at`` is one second apart per row so the
    store's recency ordering is tie-free.
    """
    rng = random.Random(seed)
    rows: List[Tuple[int, str, str, str]] = []
    for index in range(size):
        lang = LANGUAGES[index % len(LANGUAGES)]
        title_tpl, content_tpl = rng.choice(TEMPLATES[lang])
        slots = {
            "system": rng.choice(SYSTEMS),
            "service": rng.choice(SERVICES),
            "person": rng.choice(PEOPLE),
            "port": rng.choice(PORTS),
            "num": rng.choice(NUMBERS),
        }
        rows.append((
            index + 1,
            title_tpl.format(**slots),
            content_tpl.format(**slots),
            _iso(index),
        ))
    return rows


def _write_store(path: Path, rows: Sequence[Tuple[int, str, str, str]]) -> None:
    """Write the corpus rows into a fresh Engram-shaped store file."""
    conn = sqlite3.connect(str(path))
    try:
        conn.execute(
            "CREATE TABLE observations ("
            "id INTEGER PRIMARY KEY, title TEXT, content TEXT, "
            "created_at TEXT, deleted_at TEXT)"
        )
        conn.executemany(
            "INSERT INTO observations (id, title, content, created_at, deleted_at) "
            "VALUES (?, ?, ?, ?, ?)",
            [(row_id, title, content, created_at, None)
             for row_id, title, content, created_at in rows],
        )
        conn.commit()
    finally:
        conn.close()


def _source_with_knob(db_path: str, bound_on: bool) -> EngramSource:
    """An ``EngramSource`` whose bound arm is the ``RHIZOMA_ENGRAM_BOUND`` knob.

    The knob is set in the environment for the construction only (the source
    resolves it there when the explicit argument is ``None``) and the previous
    environment value is restored afterwards, so a pre-set value in the caller's
    environment can never leak into either arm.
    """
    previous = os.environ.get(ENGRAM_BOUND_ENV)
    os.environ[ENGRAM_BOUND_ENV] = "1" if bound_on else "0"
    try:
        return EngramSource(db_path=str(db_path), bound=None)
    finally:
        if previous is None:
            os.environ.pop(ENGRAM_BOUND_ENV, None)
        else:
            os.environ[ENGRAM_BOUND_ENV] = previous


def percentiles(latencies_ms: Sequence[float]) -> Dict[str, float]:
    """p50/p95/mean with the same formulas the other benches use."""
    ordered = sorted(latencies_ms)
    return {
        "p50_ms": ordered[len(ordered) // 2],
        "p95_ms": ordered[int(len(ordered) * 0.95)],
        "mean_ms": statistics.fmean(ordered),
    }


def _measure_size(rows: Sequence[Tuple[int, str, str, str]],
                  top_k: int) -> Dict[str, Any]:
    """One corpus size: both arms over every query, FULL match sets.

    Returns the per-language measurement for this size. Never raises on a
    divergence -- a divergence is a measurement, recorded with its evidence.
    """
    tmp_dir = Path(tempfile.mkdtemp(prefix="multilingual_corpus_bench_"))
    try:
        db_path = tmp_dir / "corpus.db"
        _write_store(db_path, rows)
        off_source = _source_with_knob(str(db_path), bound_on=False)
        on_source = _source_with_knob(str(db_path), bound_on=True)

        # Warm both arms outside the timed loop (connection setup, the bound's
        # cold build and cache), so the loop measures steady state on both sides.
        for lang in LANGUAGES:
            off_source.candidates(QUERIES[lang][0], top_k=top_k)
            on_source.candidates(QUERIES[lang][0], top_k=top_k)

        per_language: Dict[str, Any] = {}
        divergences: List[Dict[str, Any]] = []
        gc.disable()
        try:
            for lang in LANGUAGES:
                off_ms: List[float] = []
                on_ms: List[float] = []
                engaged = 0
                exact = 0
                for query in QUERIES[lang]:
                    started = time.perf_counter()
                    off_results = off_source.candidates(query, top_k=top_k)
                    middle = time.perf_counter()
                    on_results = on_source.candidates(query, top_k=top_k)
                    finished = time.perf_counter()
                    off_ms.append((middle - started) * 1000.0)
                    on_ms.append((finished - middle) * 1000.0)
                    if on_source._bound_last_used:
                        engaged += 1
                    if off_results == on_results:
                        exact += 1
                    else:
                        divergences.append({
                            "language": lang,
                            "query": query,
                            "off_ids": [r.get("id") for r in off_results],
                            "on_ids": [r.get("id") for r in on_results],
                        })
                total = len(QUERIES[lang])
                per_language[lang] = {
                    "queries": total,
                    "engaged": engaged,
                    "declined": total - engaged,
                    "decline_rate": (total - engaged) / total,
                    "exact_matches": exact,
                    "divergences": total - exact,
                    "off": percentiles(off_ms),
                    "on": percentiles(on_ms),
                }
        finally:
            gc.enable()

        return {
            "rows": len(rows),
            "per_language": per_language,
            "divergence_details": divergences[:5],
        }
    finally:
        # The bench's own scratch (the synthetic store); remove it so nothing
        # is left behind.
        for leftover in tmp_dir.iterdir():
            try:
                leftover.unlink()
            except OSError:
                pass
        try:
            tmp_dir.rmdir()
        except OSError:
            pass


def run_bench(seed: int = DEFAULT_SEED,
              sizes: Sequence[int] = DEFAULT_SIZES,
              top_k: int = DEFAULT_TOP_K) -> Dict[str, Any]:
    """The full measurement. Returns the report dict; never writes files."""
    per_size: Dict[str, Any] = {}
    all_divergences: List[Dict[str, Any]] = []
    for size in sizes:
        rows = build_corpus_rows(size, seed=seed)
        measured = _measure_size(rows, top_k)
        all_divergences.extend(measured.pop("divergence_details"))
        per_size[str(size)] = measured

    full_set_equality = not all_divergences
    return {
        "kind": "rhizoma.multilingual_corpus_bench",
        "method": (
            "both arms run the same public EngramSource.candidates over the "
            "same synthetic multilingual store with top_k above the corpus "
            "size, so the compared lists are the FULL match sets; the arms "
            "are the RHIZOMA_ENGRAM_BOUND knob itself (on vs off, set per "
            "source and restored after); the timed loop runs with the cyclic "
            "GC disabled; offline, stdlib only, fixed seed"
        ),
        "limitations": [
            "the queries are hand-crafted, not a natural corpus",
            "the corpus is synthetic (own scenario), not real memory data",
            "the sample is small: no universal-equivalence claim",
            "the real-data portion of S10 stays blocked on T8",
        ],
        "seed": seed,
        "sizes": list(sizes),
        "top_k": top_k,
        "languages": list(LANGUAGES),
        "queries_per_language": {lang: len(QUERIES[lang]) for lang in LANGUAGES},
        "per_size": per_size,
        "correctness": {
            "full_set_equality": full_set_equality,
            "passed": full_set_equality,
            "divergence_details": all_divergences[:5],
        },
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "environment": {
            "python": sys.version.split()[0],
            "platform": platform.platform(),
        },
    }


def _parse_sizes(raw: str) -> List[int]:
    """``--sizes`` as a comma-separated list of strictly ascending positives."""
    parts = [part.strip() for part in raw.split(",")]
    sizes: List[int] = []
    for part in parts:
        if not part:
            raise ValueError("empty size entry")
        size = int(part)
        if size <= 0:
            raise ValueError(f"size must be positive, got {size}")
        if sizes and size <= sizes[-1]:
            raise ValueError(
                f"sizes must be strictly ascending, got {size} after {sizes[-1]}")
        sizes.append(size)
    if not sizes:
        raise ValueError("no sizes given")
    return sizes


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--seed", type=int, default=DEFAULT_SEED, metavar="N",
        help=f"deterministic seed for the synthetic corpus "
             f"(default: {DEFAULT_SEED})",
    )
    parser.add_argument(
        "--sizes", default=",".join(str(s) for s in DEFAULT_SIZES),
        metavar="N[,N...]",
        help=f"comma-separated corpus sizes, strictly ascending "
             f"(default: {','.join(str(s) for s in DEFAULT_SIZES)})",
    )
    parser.add_argument(
        "--top-k", type=int, default=DEFAULT_TOP_K, metavar="N",
        help=f"results per query; above the corpus size so the comparison "
             f"covers the FULL match set (default: {DEFAULT_TOP_K})",
    )
    parser.add_argument(
        "--out", default=None, metavar="PATH",
        help="write the JSON report to this path instead of stdout",
    )
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    if args.top_k <= 0:
        print("error: --top-k must be a positive integer", file=sys.stderr)
        return 2
    try:
        sizes = _parse_sizes(args.sizes)
    except ValueError as error:
        print(f"error: --sizes: {error}", file=sys.stderr)
        return 2

    report = run_bench(seed=args.seed, sizes=sizes, top_k=args.top_k)
    payload = json.dumps(report, indent=2, sort_keys=True) + "\n"
    if args.out:
        out_path = Path(args.out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(payload, encoding="utf-8")
    else:
        sys.stdout.write(payload)

    if not report["correctness"]["passed"]:
        print("error: full-set equality failed -- the bound lost results on "
              "at least one query; see correctness.divergence_details",
              file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
