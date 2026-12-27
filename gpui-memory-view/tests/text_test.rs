//! G5 behavior tests: the detail panel renders record content as readable
//! text (markdown stripped) and the metric bars align with their numbers.
//! Pure — no window needed.

use rhizoma_view::text::{metric_fill_fraction, strip_markdown};

/// Bold, inline code and list markers — exactly the markdown the owner's
/// detail panel printed raw (`**What**: …`, `` `path` ``, `- item`).
#[test]
fn strips_bold_code_and_list_markers() {
    assert_eq!(strip_markdown("**What**: configured"), "What: configured");
    assert_eq!(
        strip_markdown("see `~/.config/x.json` now"),
        "see ~/.config/x.json now"
    );
    assert_eq!(
        strip_markdown("- core reads providers"),
        "• core reads providers"
    );
    assert_eq!(strip_markdown("* episodic"), "• episodic");
    assert_eq!(strip_markdown("+ plus"), "• plus");
}

/// Headings, blockquotes and horizontal rules lose their markers.
#[test]
fn strips_headings_quotes_and_rules() {
    assert_eq!(strip_markdown("## Learned"), "Learned");
    assert_eq!(strip_markdown("> a quote"), "a quote");
    assert_eq!(strip_markdown("before\n---\nafter"), "before\nafter");
}

/// Code fences drop their fence lines but keep the (already readable)
/// content.
#[test]
fn strips_code_fences_keeps_content() {
    assert_eq!(strip_markdown("```rust\nfn main() {}\n```"), "fn main() {}");
}

/// Links collapse to their text; images to their alt.
#[test]
fn strips_links_and_images() {
    assert_eq!(
        strip_markdown("see [the docs](https://x.test/a) now"),
        "see the docs now"
    );
    assert_eq!(strip_markdown("![alt text](img.png)"), "alt text");
}

/// Single underscores are identifiers, not emphasis: `mem_0101` and
/// `rate_limiter` survive untouched.
#[test]
fn keeps_single_underscore_identifiers() {
    assert_eq!(
        strip_markdown("id mem_0101 and rate_limiter"),
        "id mem_0101 and rate_limiter"
    );
    assert_eq!(
        strip_markdown("__bold__ stays bold-free"),
        "bold stays bold-free"
    );
}

/// The owner's real record content reads as clean text.
#[test]
fn owner_content_reads_as_text() {
    let raw = "**What**: Full ecosystem audit.\n**Why**: User wants routing.\n**Learned**:\n- `~/.gentle-shell/agent/models.json` is shared: Pi core reads `providers`.";
    let clean = strip_markdown(raw);
    assert_eq!(
        clean,
        "What: Full ecosystem audit.\nWhy: User wants routing.\nLearned:\n• ~/.gentle-shell/agent/models.json is shared: Pi core reads providers."
    );
    assert!(!clean.contains("**"), "no bold markers left");
    assert!(!clean.contains('`'), "no code markers left");
}

/// Metric bar fill fractions: the bar width tracks the number exactly.
#[test]
fn metric_fill_fraction_tracks_the_value() {
    // 0..1 domain.
    assert_eq!(metric_fill_fraction(0.0, (0.0, 1.0)), 0.0);
    assert_eq!(metric_fill_fraction(0.5, (0.0, 1.0)), 0.5);
    assert_eq!(metric_fill_fraction(1.0, (0.0, 1.0)), 1.0);
    // -1..1 domain (valence): 0 is the middle.
    assert_eq!(metric_fill_fraction(-1.0, (-1.0, 1.0)), 0.0);
    assert_eq!(metric_fill_fraction(0.0, (-1.0, 1.0)), 0.5);
    assert_eq!(metric_fill_fraction(1.0, (-1.0, 1.0)), 1.0);
    // Out-of-range clamps.
    assert_eq!(metric_fill_fraction(2.0, (0.0, 1.0)), 1.0);
    assert_eq!(metric_fill_fraction(-3.0, (0.0, 1.0)), 0.0);
}
