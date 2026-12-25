//! Deterministic wiki-form generation and rendering, migrated from the audited
//! `src/rhizoma/context/wiki_form.py`.

mod common;

use std::collections::BTreeMap;
use std::fs;

use common::*;
use rhizoma_context::wiki_form::{
    CAPTURED_REASON, ContextDelta, DEFAULT_WIKI_DIR, Digest, INDEX_FILENAME, LOG_FILENAME,
    LintReport, LogEntry, MAX_LINK_BODY, MIXED_REASON, WIKI_DIR_ENV, WIKI_DIR_LEGACY_ENV, WikiNote,
    WikiObservation, append_log, apply_deltas, capture, derive_backlinks, digest, emit_wikilink,
    extract_wikilinks, index_md, lint, log_md, resolve_wiki_dir, write_index,
};
use rhizoma_domain::Scope;

fn note(slug: &str, title: &str, content: &str) -> WikiNote {
    WikiNote::new(slug, title, content)
}

fn observation(slug: &str, item: &str) -> WikiObservation {
    WikiObservation::new(slug, item)
}

fn env(pairs: &[(&str, &str)]) -> BTreeMap<String, String> {
    pairs
        .iter()
        .map(|(key, value)| ((*key).to_string(), (*value).to_string()))
        .collect()
}

#[test]
fn extract_wikilinks_keeps_unique_targets_in_first_appearance_order() {
    let text = "See [[alpha]], [[Beta Page|be]], [[gamma#Section]], \
                [[delta#Head|shown]], [[alpha]] again, [[  spaced  ]], \
                [[ελληνικά]], [[日本語|語]], and [[beta#|x]].";
    assert_eq!(
        extract_wikilinks(text),
        vec![
            "alpha",
            "Beta Page",
            "gamma",
            "delta",
            "spaced",
            "ελληνικά",
            "日本語",
            "beta",
        ]
    );
    assert!(extract_wikilinks("").is_empty());
    assert!(extract_wikilinks("no links here").is_empty());
}

#[test]
fn extract_wikilinks_ignores_malformed_bodies() {
    let too_long = "x".repeat(201);
    let text = format!(
        "[[ ]] [[]] [[unclosed [[a[b]] [[a|b|c]] [[#only]] [[a#]] [[{too_long}]] [[ok]] [[tail"
    );
    assert_eq!(extract_wikilinks(&text), vec!["a", "ok"]);
}

#[test]
fn emit_wikilink_roundtrips_and_rejects_unroundtrippable_input() {
    assert_eq!(emit_wikilink("alpha", None).expect("emits"), "[[alpha]]");
    assert_eq!(
        emit_wikilink("alpha", Some("Alpha Page")).expect("emits"),
        "[[alpha|Alpha Page]]"
    );
    assert_eq!(emit_wikilink(" alpha ", None).expect("emits"), "[[alpha]]");

    for target in ["alpha", "Beta Page", "ελληνικά", "日本語", "a_b-c.d"] {
        let plain = emit_wikilink(target, None).expect("emits");
        assert_eq!(extract_wikilinks(&plain), vec![target.to_string()]);
        let aliased = emit_wikilink(target, Some("shown")).expect("emits");
        assert_eq!(extract_wikilinks(&aliased), vec![target.to_string()]);
    }

    for bad in [
        "",
        "   ",
        "a[b",
        "a]b",
        "a|b",
        "a#b",
        "a\nb",
        "a\rb",
        &"x".repeat(201),
    ] {
        assert!(
            emit_wikilink(bad, None).is_err(),
            "expected refusal for {bad:?}"
        );
    }
    for bad_label in ["", "   ", "a|b", "a\nb", "a[b", "a]b"] {
        assert!(
            emit_wikilink("alpha", Some(bad_label)).is_err(),
            "expected refusal for label {bad_label:?}"
        );
    }
    let too_long_label = emit_wikilink("alpha", Some(&"y".repeat(200)));
    assert!(too_long_label.is_err());
    assert_eq!(MAX_LINK_BODY, 200);
}

#[test]
fn backlinks_include_orphans_and_ignore_unknown_ambiguous_and_self_links() {
    let notes = vec![
        note(
            "alpha",
            "Alpha Page",
            "[[beta]] [[Gamma Title]] [[alpha]] [[ghost]] [[Twin]] [[one]]",
        ),
        note("beta", "Beta Page", "no links"),
        note("gamma", "Gamma Title", "[[alpha]] and [[beta|B]]"),
        note("delta", "Delta Page", "isolated"),
        note("one", "Twin", ""),
        note("two", "Twin", ""),
    ];
    let backlinks = derive_backlinks(&notes).expect("derives");
    let keys: Vec<&str> = backlinks.keys().map(String::as_str).collect();
    assert_eq!(keys, vec!["alpha", "beta", "delta", "gamma", "one", "two"]);
    assert_eq!(backlinks["alpha"], vec!["gamma"]);
    assert_eq!(backlinks["beta"], vec!["alpha", "gamma"]);
    assert!(backlinks["delta"].is_empty());
    assert_eq!(backlinks["gamma"], vec!["alpha"]);
    assert_eq!(backlinks["one"], vec!["alpha"]);
    assert!(backlinks["two"].is_empty());

    // Only note content is scanned; a link-looking title is never a link.
    let solo = vec![note("solo", "[[alpha]]", "")];
    assert!(derive_backlinks(&solo).expect("derives")["solo"].is_empty());
    assert!(derive_backlinks(&[]).expect("derives").is_empty());

    let duplicate = vec![note("dup", "A", ""), note("dup", "B", "")];
    assert!(derive_backlinks(&duplicate).is_err());
}

#[test]
fn lint_reports_exact_sorted_contradictions_stale_claims_and_orphans() {
    let notes = vec![
        note(
            "alpha",
            "Alpha",
            "contradicts: beta\nstale: cache is warm\nstale: cache is warm\n\
             some text stale: ignored here\nlinks [[beta]]",
        ),
        note(
            "beta",
            "Beta",
            "contradicts: alpha\ncontradicts: ghost\ncontradicts: beta\n\
             stale: old claim\nsee [[gamma]] and [[alpha]]",
        ),
        note("gamma", "Gamma", "stale:   "),
        note("delta", "Delta", "no links"),
        note("twin1", "Twin", ""),
        note("twin2", "Twin", ""),
    ];
    let report = lint(&notes).expect("lints");
    assert_eq!(
        report,
        LintReport {
            contradictions: vec![
                "alpha contradicts beta".to_string(),
                "beta contradicts alpha".to_string(),
                "duplicate title: Twin".to_string(),
            ],
            stale_claims: vec![
                "alpha: cache is warm".to_string(),
                "beta: old claim".to_string(),
            ],
            orphan_pages: vec![
                "delta".to_string(),
                "twin1".to_string(),
                "twin2".to_string(),
            ],
        }
    );
}

#[test]
fn lint_accepts_case_insensitive_indented_markers_and_clean_wikis() {
    let noisy = vec![
        note(
            "alpha",
            "Alpha",
            "  Contradicts : beta  \n\tstale :  cache cold  ",
        ),
        note("beta", "Beta", "[[alpha]]"),
    ];
    let report = lint(&noisy).expect("lints");
    assert_eq!(report.contradictions, vec!["alpha contradicts beta"]);
    assert_eq!(report.stale_claims, vec!["alpha: cache cold"]);

    let clean = vec![note("a", "A", "[[b]]"), note("b", "B", "[[a]]")];
    assert_eq!(lint(&clean).expect("lints"), LintReport::default());
    assert_eq!(lint(&[]).expect("lints"), LintReport::default());
    assert!(lint(&[note("dup", "A", ""), note("dup", "B", "")]).is_err());
}

#[test]
fn capture_is_deterministic_sorted_and_input_order_independent() {
    let observations = vec![
        observation("beta", "second").with_reason("ingest"),
        observation("alpha", "z").with_reason("ingest"),
        observation("beta", "first").with_reason("ingest"),
        observation("alpha", "a").with_reason("ingest"),
        observation("alpha", "z").with_reason("ingest"),
        observation("gamma", "only").with_reason("review"),
        observation("delta", "one").with_reason("a"),
        observation("delta", "two").with_reason("b"),
        observation("epsilon", "defaulted"),
    ];
    let expected = vec![
        ContextDelta::new("alpha", vec!["a", "z"], "ingest"),
        ContextDelta::new("beta", vec!["first", "second"], "ingest"),
        ContextDelta::new("delta", vec!["one", "two"], MIXED_REASON),
        ContextDelta::new("epsilon", vec!["defaulted"], CAPTURED_REASON),
        ContextDelta::new("gamma", vec!["only"], "review"),
    ];
    assert_eq!(capture(&observations).expect("captures"), expected);
    let mut reversed = observations.clone();
    reversed.reverse();
    assert_eq!(capture(&reversed).expect("captures"), expected);
    assert!(capture(&[]).expect("captures").is_empty());
}

#[test]
fn capture_rejects_blank_observations_loudly() {
    let bad = vec![
        observation("", "x"),
        observation("   ", "x"),
        observation("s", ""),
        observation("s", "  "),
        observation("s", "x").with_reason("   "),
    ];
    for candidate in bad {
        assert!(capture(&[candidate]).is_err());
    }
}

#[test]
fn apply_deltas_is_append_only_and_idempotent() {
    let notes = vec![
        WikiNote::new("alpha", "Alpha", "# Alpha\n- existing\n")
            .with_sources(vec!["raw.md".to_string()]),
    ];
    let deltas = vec![
        ContextDelta::new("alpha", vec!["existing", "new item"], "ingest"),
        ContextDelta::new("beta", vec!["fresh", "later"], "ingest"),
    ];
    let result = apply_deltas(&notes, &deltas).expect("applies");
    assert_eq!(
        result,
        vec![
            WikiNote::new("alpha", "Alpha", "# Alpha\n- existing\n- new item")
                .with_sources(vec!["raw.md".to_string()]),
            WikiNote::new("beta", "beta", "- fresh\n- later"),
        ]
    );
    assert!(result[0].content.starts_with(&notes[0].content));

    // Idempotent: a second application is a no-op.
    assert_eq!(apply_deltas(&result, &deltas).expect("applies"), result);

    // Existing content without a trailing newline gets a separator only.
    let no_newline = vec![note("a", "A", "old")];
    let appended = apply_deltas(
        &no_newline,
        &[ContextDelta::new("a", vec!["one", "two"], "r")],
    )
    .expect("applies");
    assert_eq!(appended[0].content, "old\n- one\n- two");
    assert_eq!(appended[0].title, "A");

    // Empty existing content receives the bullets directly.
    let empty = vec![note("a", "A", "")];
    let appended =
        apply_deltas(&empty, &[ContextDelta::new("a", vec!["one"], "r")]).expect("applies");
    assert_eq!(appended[0].content, "- one");

    // An empty delta changes nothing and invents no note.
    assert_eq!(
        apply_deltas(
            &notes,
            &[ContextDelta::new("alpha", Vec::<&str>::new(), "r")]
        )
        .expect("applies"),
        notes
    );
    assert_eq!(
        apply_deltas(
            &notes,
            &[ContextDelta::new("beta", Vec::<&str>::new(), "r")]
        )
        .expect("applies"),
        notes
    );

    // Input notes are never mutated.
    assert_eq!(
        notes[0],
        WikiNote::new("alpha", "Alpha", "# Alpha\n- existing\n")
            .with_sources(vec!["raw.md".to_string()])
    );
}

#[test]
fn apply_deltas_rejects_invalid_deltas_and_preserves_state() {
    let notes = vec![note("alpha", "Alpha", "orig")];
    for bad in [
        ContextDelta::new("", vec!["x"], "r"),
        ContextDelta::new("   ", vec!["x"], "r"),
        ContextDelta::new("alpha", vec![""], "r"),
        ContextDelta::new("alpha", vec!["   "], "r"),
    ] {
        assert!(apply_deltas(&notes, &[bad]).is_err());
        assert_eq!(notes[0].content, "orig");
    }
    assert!(apply_deltas(&[note("dup", "A", ""), note("dup", "B", "")], &[]).is_err());
}

#[test]
fn digest_composes_capture_and_lint_read_only() {
    let notes = vec![note("alpha", "Alpha", "[[beta]]"), note("beta", "Beta", "")];
    let observations = vec![observation("alpha", "fact").with_reason("ingest")];
    let result = digest(&observations, &notes).expect("digests");
    assert_eq!(result.deltas, capture(&observations).expect("captures"));
    assert_eq!(result.report, lint(&notes).expect("lints"));
    assert_eq!(
        digest(&[], &[]).expect("digests"),
        Digest {
            deltas: vec![],
            report: LintReport::default(),
        }
    );
}

#[test]
fn index_md_and_log_md_render_the_exact_audited_surfaces() {
    let notes = vec![
        WikiNote::new("beta", "Beta Page", "[[alpha]]")
            .with_sources(vec!["a.md".to_string(), "b.md".to_string()]),
        note("alpha", "Alpha Page", ""),
    ];
    assert_eq!(
        index_md(&notes).expect("renders"),
        "# Wiki Index\n\
         \n\
         - [[alpha]] \u{2014} Alpha Page (sources: 0, backlinks: 1)\n\
         - [[beta]] \u{2014} Beta Page (sources: 2, backlinks: 0)\n"
    );
    assert_eq!(
        index_md(&[]).expect("renders"),
        "# Wiki Index\n\n(no notes)\n"
    );
    assert!(index_md(&[note("dup", "A", ""), note("dup", "B", "")]).is_err());

    let entries = vec![
        LogEntry::new("ingested [[alpha]]").with_at("2026-12-15"),
        LogEntry::from("plain note"),
        LogEntry::new("no date").with_at("   "),
    ];
    assert_eq!(
        log_md(&entries).expect("renders"),
        "# Wiki Log\n\
         \n\
         - 2026-12-15 \u{2014} ingested [[alpha]]\n\
         - plain note\n\
         - no date\n"
    );
    let order = log_md(&[LogEntry::from("b"), LogEntry::from("a")]).expect("renders");
    assert_eq!(
        order.lines().skip(2).collect::<Vec<_>>(),
        vec!["- b", "- a"]
    );
    assert_eq!(log_md(&[]).expect("renders"), "# Wiki Log\n");

    for bad in [
        LogEntry::new(""),
        LogEntry::new("   "),
        LogEntry::new("line\nbreak"),
        LogEntry::new("ok").with_at("date\nbreak"),
    ] {
        assert!(log_md(&[bad]).is_err());
    }
}

#[test]
fn wiki_notes_and_observations_can_be_generated_from_records_and_items() {
    let record = episodic_record(
        "rec-1",
        "the record body",
        Scope::Private(agent("agent:ada")),
        "agent:ada",
        1_000,
    );
    let from_record = WikiNote::from_record(&record);
    assert_eq!(from_record.slug, "rec-1");
    assert_eq!(from_record.content, "the record body");
    assert!(from_record.sources.is_empty());

    let generated = index_md(&[from_record]).expect("renders");
    assert!(generated.contains("- [[rec-1]] \u{2014} "));

    let record_observation = WikiObservation::from_record(&record);
    assert_eq!(record_observation.slug, "rec-1");
    assert_eq!(record_observation.item, "the record body");

    let item = item("item-1", "Item Title", "the item body", 0.9);
    let item_observation = WikiObservation::from_context_item(&item).expect("maps");
    assert_eq!(item_observation.slug, "item-1");
    assert_eq!(item_observation.item, "the item body");
    assert_eq!(
        capture(&[record_observation, item_observation]).expect("captures"),
        vec![
            ContextDelta::new("item-1", vec!["the item body"], CAPTURED_REASON),
            ContextDelta::new("rec-1", vec!["the record body"], CAPTURED_REASON),
        ]
    );
    assert!(WikiObservation::from_context_item(&plain("body", 0.1)).is_err());
}

#[test]
fn resolve_wiki_dir_is_injectable_wins_by_head_and_creates_nothing() {
    assert_eq!(WIKI_DIR_ENV, "RHIZOMA_WIKI_DIR");
    assert_eq!(WIKI_DIR_LEGACY_ENV, "JAI_CTX_WIKI_DIR");

    assert_eq!(
        resolve_wiki_dir(Some(&env(&[
            ("RHIZOMA_WIKI_DIR", "/rhizoma-wiki"),
            ("JAI_CTX_WIKI_DIR", "/legacy-wiki")
        ]))),
        std::path::Path::new("/rhizoma-wiki")
    );
    assert_eq!(
        resolve_wiki_dir(Some(&env(&[("JAI_CTX_WIKI_DIR", "/legacy-wiki")]))),
        std::path::Path::new("/legacy-wiki")
    );
    let home = env(&[("HOME", "/home/tester")]);
    let blank_legacy = env(&[("HOME", "/home/tester"), ("JAI_CTX_WIKI_DIR", "   ")]);
    assert_eq!(
        resolve_wiki_dir(Some(&blank_legacy)),
        std::path::Path::new("/home/tester/.jai-context/wiki")
    );
    let with_tilde = env(&[("HOME", "/home/tester"), ("JAI_CTX_WIKI_DIR", "~/w")]);
    assert_eq!(
        resolve_wiki_dir(Some(&with_tilde)),
        std::path::Path::new("/home/tester/w")
    );
    assert_eq!(
        resolve_wiki_dir(Some(&home)),
        std::path::Path::new("/home/tester/.jai-context/wiki")
    );
    assert_eq!(DEFAULT_WIKI_DIR, "~/.jai-context/wiki");
}

#[test]
fn write_helpers_validate_before_touching_disk_and_append_only() {
    let scratch = tempfile::tempdir().expect("temp dir");
    let wiki_dir = scratch.path().join("out").join("wiki");
    let notes = vec![note("alpha", "Alpha Page", "")];

    // Invalid input is refused before anything is created on disk.
    assert!(write_index(&wiki_dir, &[note("dup", "A", ""), note("dup", "B", "")]).is_err());
    assert!(!wiki_dir.exists());
    assert!(append_log(&wiki_dir, &LogEntry::new("")).is_err());
    assert!(!wiki_dir.exists());

    let index_path = write_index(&wiki_dir, &notes).expect("writes index");
    assert_eq!(index_path, wiki_dir.join(INDEX_FILENAME));
    assert_eq!(
        fs::read_to_string(&index_path).expect("reads"),
        index_md(&notes).expect("renders")
    );

    let log_path = append_log(
        &wiki_dir,
        &LogEntry::new("ingested [[alpha]]").with_at("2026-12-15"),
    )
    .expect("writes log");
    assert_eq!(log_path, wiki_dir.join(LOG_FILENAME));
    let first = fs::read_to_string(&log_path).expect("reads");
    assert_eq!(
        first,
        "# Wiki Log\n\n- 2026-12-15 \u{2014} ingested [[alpha]]\n"
    );

    append_log(&wiki_dir, &LogEntry::from("plain note")).expect("appends log");
    let second = fs::read_to_string(&log_path).expect("reads");
    assert!(second.starts_with(&first));
    assert_eq!(second, format!("{first}- plain note\n"));

    assert!(append_log(&wiki_dir, &LogEntry::new("rejected")).is_ok());
    let before = fs::read_to_string(&log_path).expect("reads");
    assert!(append_log(&wiki_dir, &LogEntry::new("   ")).is_err());
    assert_eq!(fs::read_to_string(&log_path).expect("reads"), before);

    // An existing log without a trailing newline still gets one separator.
    let manual = scratch.path().join("manual");
    fs::create_dir_all(&manual).expect("mkdir");
    fs::write(manual.join(LOG_FILENAME), "# Wiki Log\n- first").expect("seed");
    append_log(&manual, &LogEntry::from("second")).expect("appends");
    assert_eq!(
        fs::read_to_string(manual.join(LOG_FILENAME)).expect("reads"),
        "# Wiki Log\n- first\n- second\n"
    );
}
