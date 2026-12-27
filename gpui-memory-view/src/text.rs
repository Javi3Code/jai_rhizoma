//! G5: readable text for the detail panel, and metric-bar geometry.
//!
//! The owner's detail panel printed record content raw — markdown
//! markers (`**What**:`), inline code (`` `path` ``) and list dashes
//! showed up verbatim, and the metric bars did not line up with their
//! numbers. These helpers strip the markdown to plain readable text and
//! give the bars an exact fill fraction. Pure — no window needed.

/// Strip markdown to readable plain text.
///
/// Conservative by design: it removes the markers that made the owner's
/// panel unreadable — bold (`**`/`__`), inline code (`` ` ``), list
/// dashes (`-`/`*`/`+` → `•`), headings (`#`), blockquotes (`>`),
/// horizontal rules, code fences (fence lines dropped, content kept),
/// links (`[text](url)` → text) and images (`![alt](url)` → alt) — but
/// it never touches single-underscore identifiers (`mem_0101`,
/// `rate_limiter`), which are data, not emphasis.
pub fn strip_markdown(s: &str) -> String {
    let mut out_lines: Vec<String> = Vec::new();
    let mut in_fence = false;

    for line in s.lines() {
        let trimmed = line.trim();

        // Code fences: the fence lines themselves are dropped; their
        // content stays (it is already readable text).
        if trimmed.starts_with("```") || trimmed.starts_with("~~~") {
            in_fence = !in_fence;
            continue;
        }
        if in_fence {
            out_lines.push(line.to_string());
            continue;
        }

        // Horizontal rules: 3+ matching -/*/_ characters and nothing else.
        if is_horizontal_rule(trimmed) {
            continue;
        }

        let mut line = trimmed.to_string();

        // Headings: drop the leading # markers.
        let hashes = line.chars().take_while(|&c| c == '#').count();
        if (1..=6).contains(&hashes) {
            let rest = &line[hashes..];
            if rest.is_empty() || rest.starts_with(' ') {
                line = rest.trim_start().to_string();
            }
        }

        // Blockquotes: drop the leading > markers.
        while let Some(rest) = line.strip_prefix('>') {
            line = rest.trim_start().to_string();
        }

        // List markers: - / * / + become a readable bullet.
        for marker in ["- ", "* ", "+ "] {
            if let Some(rest) = line.strip_prefix(marker) {
                line = format!("• {rest}");
                break;
            }
        }

        // Inline syntax.
        let line = strip_inline_markdown(&line);

        out_lines.push(line.trim_end().to_string());
    }

    // Collapse runs of blank lines into a single one, then trim the ends.
    let mut result = String::new();
    let mut blank_run = 0;
    for line in out_lines {
        if line.trim().is_empty() {
            blank_run += 1;
            if blank_run == 1 {
                result.push('\n');
            }
        } else {
            blank_run = 0;
            result.push_str(&line);
            result.push('\n');
        }
    }
    while result.ends_with('\n') {
        result.pop();
    }
    result
}

/// A line of only 3+ `-`, `*` or `_` characters (spaces allowed) is a
/// horizontal rule.
fn is_horizontal_rule(trimmed: &str) -> bool {
    let mut seen: Option<char> = None;
    let mut count = 0;
    for c in trimmed.chars() {
        match c {
            '-' | '*' | '_' => {
                if seen.is_none() {
                    seen = Some(c);
                } else if seen != Some(c) {
                    return false;
                }
                count += 1;
            }
            ' ' => {}
            _ => return false,
        }
    }
    count >= 3
}

/// Strip inline markdown from a single line: `**bold**`, `__bold__`,
/// `` `code` ``, `[text](url)` and `![alt](url)`. Single underscores and
/// lone asterisks are left alone (identifiers and stray emphasis).
fn strip_inline_markdown(line: &str) -> String {
    let mut out = line.to_string();

    // Images first: ![alt](url) → alt (the leading ! goes too).
    while let Some(start) = out.find("![") {
        let Some(rel_bracket) = out[start..].find("](") else {
            break;
        };
        let bracket_end = start + rel_bracket; // index of ']'
        let alt = out[start + 2..bracket_end].to_string();
        let Some(rel_paren) = out[bracket_end + 2..].find(')') else {
            break;
        };
        let paren_end = bracket_end + 2 + rel_paren;
        out = format!("{}{}{}", &out[..start], alt, &out[paren_end + 1..]);
    }

    // Links: [text](url) → text.
    while let Some(start) = out.find('[') {
        let Some(rel_bracket) = out[start..].find("](") else {
            break;
        };
        let bracket_end = start + rel_bracket; // index of ']'
        let text = out[start + 1..bracket_end].to_string();
        let Some(rel_paren) = out[bracket_end + 2..].find(')') else {
            break;
        };
        let paren_end = bracket_end + 2 + rel_paren;
        out = format!("{}{}{}", &out[..start], text, &out[paren_end + 1..]);
    }

    // Bold: **text** → text.
    out = strip_pair(&out, "**");
    // Bold: __text__ → text.
    out = strip_pair(&out, "__");
    // Inline code: `text` → text.
    out = strip_pair(&out, "`");

    out
}

/// Remove every `marker…marker` pair, keeping the inner text. An
/// unterminated marker is left literal.
fn strip_pair(s: &str, marker: &str) -> String {
    let mut out = s.to_string();
    while let Some(start) = out.find(marker) {
        let Some(rel_end) = out[start + marker.len()..].find(marker) else {
            break;
        };
        let end = start + marker.len() + rel_end;
        let inner = out[start + marker.len()..end].to_string();
        out = format!("{}{}{}", &out[..start], inner, &out[end + marker.len()..]);
    }
    out
}

/// The fill fraction (0.0..=1.0) of a metric bar whose value lives in
/// `domain`. The bar width tracks the number exactly — the owner's bars
/// did not line up with their values.
pub fn metric_fill_fraction(value: f32, domain: (f32, f32)) -> f32 {
    let (lo, hi) = domain;
    if hi <= lo {
        return 0.0;
    }
    ((value - lo) / (hi - lo)).clamp(0.0, 1.0)
}
