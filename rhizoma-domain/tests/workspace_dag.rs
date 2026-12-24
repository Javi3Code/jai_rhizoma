//! Workspace policy test: parses the root and member `Cargo.toml` manifests with a
//! small strict line-based TOML reader (no extra dependencies) and enforces the
//! FASE 1 workspace DAG, profile and compile-efficiency invariants.

use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::path::{Component, Path, PathBuf};

const HEAVY_CRATES: &[&str] = &["wasmtime", "candle", "onnxruntime", "tantivy"];
const ZERO_INTERNAL_DEPENDENCY_CRATES: &[&str] = &["rhizoma-domain", "rhizoma-observability"];

fn repo_root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .expect("rhizoma-domain must live directly under the repository root")
        .to_path_buf()
}

// ---------------------------------------------------------------------------
// Strict line-based TOML reader for the subset used by workspace manifests.
// Assumptions: double-quoted strings, single-line or continued arrays/brace
// values, inline-table dependencies (`name = { ... }`), and single-line strings.
// Anything outside that subset panics with a descriptive message.
// ---------------------------------------------------------------------------

/// Which table a key currently belongs to.
///
/// A `[table]` header re-opens the same named table (allowing additions, and
/// still refusing duplicate keys inside it), while every `[[table]]` header
/// starts a fresh table instance appended to that array of tables.
enum Section {
    None,
    Table(String),
    ArrayTable { name: String, index: usize },
}

#[derive(Debug, Default)]
struct Manifest {
    tables: BTreeMap<String, BTreeMap<String, String>>,
    array_tables: BTreeMap<String, Vec<BTreeMap<String, String>>>,
}

impl Manifest {
    fn parse(source: &str, label: &str) -> Self {
        let mut tables: BTreeMap<String, BTreeMap<String, String>> = BTreeMap::new();
        let mut array_tables: BTreeMap<String, Vec<BTreeMap<String, String>>> = BTreeMap::new();
        let mut section = Section::None;
        let mut lines = source.lines().enumerate();
        while let Some((index, raw_line)) = lines.next() {
            let line_no = index + 1;
            let stripped = strip_comment(raw_line, label, line_no);
            let line = stripped.trim();
            if line.is_empty() {
                continue;
            }
            if let Some(rest) = line.strip_prefix('[') {
                if let Some(inner) = rest.strip_prefix('[') {
                    let header = inner.strip_suffix("]]").unwrap_or_else(|| {
                        panic!("{label}:{line_no}: unterminated array-of-tables header `{line}`")
                    });
                    let header = header.trim();
                    assert!(
                        !header.is_empty(),
                        "{label}:{line_no}: empty array-of-tables header `{line}`"
                    );
                    let entries = array_tables.entry(header.to_string()).or_default();
                    entries.push(BTreeMap::new());
                    section = Section::ArrayTable {
                        name: header.to_string(),
                        index: entries.len() - 1,
                    };
                } else {
                    let header = rest.strip_suffix(']').unwrap_or_else(|| {
                        panic!("{label}:{line_no}: unterminated table header `{line}`")
                    });
                    let header = header.trim();
                    assert!(
                        !header.is_empty(),
                        "{label}:{line_no}: empty table header `{line}`"
                    );
                    section = Section::Table(header.to_string());
                }
                continue;
            }
            let (key, value_start) = split_key_value(line)
                .unwrap_or_else(|| panic!("{label}:{line_no}: expected `key = value`, got `{line}`"));
            assert!(
                !key.is_empty(),
                "{label}:{line_no}: empty key in `{line}`"
            );
            assert!(
                !value_start.is_empty(),
                "{label}:{line_no}: missing value for `{key}`"
            );
            assert!(
                !matches!(section, Section::None),
                "{label}:{line_no}: key `{key}` appears before any table header"
            );
            let mut value = value_start.trim().to_string();
            while !value_is_balanced(&value) {
                let Some((next_index, next_line)) = lines.next() else {
                    panic!("{label}:{line_no}: unterminated value for `{key}`");
                };
                let next_no = next_index + 1;
                let next = strip_comment(next_line, label, next_no);
                let next = next.trim();
                assert!(
                    !next.is_empty(),
                    "{label}:{next_no}: empty continuation inside `{key}`"
                );
                value.push(' ');
                value.push_str(next);
            }
            let (table_label, table) = match &section {
                Section::None => unreachable!("section presence was asserted above"),
                Section::Table(name) => (
                    format!("[{name}]"),
                    tables.entry(name.clone()).or_default(),
                ),
                Section::ArrayTable { name, index } => (
                    format!("[[{name}]]"),
                    array_tables
                        .get_mut(name)
                        .expect("array-of-tables entries were registered by their header")
                        .get_mut(*index)
                        .expect("array-of-tables entry index comes from that registration"),
                ),
            };
            assert!(
                table.insert(key.to_string(), value).is_none(),
                "{label}:{line_no}: duplicate key `{key}` in table `{table_label}`"
            );
        }
        Manifest {
            tables,
            array_tables,
        }
    }

    /// Entries collected under a `[[table]]` array-of-tables header, in source order.
    fn array_table(&self, table: &str) -> &[BTreeMap<String, String>] {
        match self.array_tables.get(table) {
            Some(entries) => entries.as_slice(),
            None => &[],
        }
    }

    fn require_raw(&self, table: &str, key: &str, label: &str) -> &str {
        self.tables
            .get(table)
            .and_then(|entries| entries.get(key))
            .map(String::as_str)
            .unwrap_or_else(|| panic!("{label}: missing `{key}` in `[{table}]`"))
    }

    fn require_string(&self, table: &str, key: &str, label: &str) -> String {
        parse_string(self.require_raw(table, key, label), label, key)
    }

    fn require_string_array(&self, table: &str, key: &str, label: &str) -> Vec<String> {
        parse_string_array(self.require_raw(table, key, label), label, key)
    }
}

fn strip_comment<'a>(line: &'a str, label: &str, line_no: usize) -> &'a str {
    let bytes = line.as_bytes();
    let mut quote: Option<u8> = None;
    let mut i = 0;
    while i < bytes.len() {
        let byte = bytes[i];
        match quote {
            Some(q) => {
                if q == b'"' && byte == b'\\' {
                    i += 2;
                    continue;
                }
                if byte == q {
                    quote = None;
                }
            }
            None => match byte {
                b'"' | b'\'' => quote = Some(byte),
                b'#' => return &line[..i],
                _ => {}
            },
        }
        i += 1;
    }
    assert!(
        quote.is_none(),
        "{label}:{line_no}: unterminated string in `{line}`"
    );
    line
}

fn split_key_value(input: &str) -> Option<(&str, &str)> {
    let bytes = input.as_bytes();
    let mut quote: Option<u8> = None;
    let mut i = 0;
    while i < bytes.len() {
        let byte = bytes[i];
        match quote {
            Some(q) => {
                if q == b'"' && byte == b'\\' {
                    i += 2;
                    continue;
                }
                if byte == q {
                    quote = None;
                }
            }
            None => match byte {
                b'"' | b'\'' => quote = Some(byte),
                b'=' => {
                    let key = input[..i].trim();
                    let value = input[i + 1..].trim();
                    return Some((key, value));
                }
                _ => {}
            },
        }
        i += 1;
    }
    None
}

fn value_is_balanced(value: &str) -> bool {
    let mut chars = value.chars();
    let mut quote: Option<char> = None;
    let mut square = 0i32;
    let mut curly = 0i32;
    while let Some(c) = chars.next() {
        match quote {
            Some(q) => {
                if q == '"' && c == '\\' {
                    chars.next();
                } else if c == q {
                    quote = None;
                }
            }
            None => match c {
                '"' | '\'' => quote = Some(c),
                '[' => square += 1,
                ']' => square -= 1,
                '{' => curly += 1,
                '}' => curly -= 1,
                _ => {}
            },
        }
    }
    quote.is_none() && square == 0 && curly == 0
}

fn split_top_level(input: &str) -> Vec<&str> {
    let bytes = input.as_bytes();
    let mut parts = Vec::new();
    let mut quote: Option<u8> = None;
    let mut depth = 0i32;
    let mut start = 0usize;
    let mut i = 0usize;
    while i < bytes.len() {
        let byte = bytes[i];
        match quote {
            Some(q) => {
                if q == b'"' && byte == b'\\' {
                    i += 2;
                    continue;
                }
                if byte == q {
                    quote = None;
                }
            }
            None => match byte {
                b'"' | b'\'' => quote = Some(byte),
                b'[' | b'{' | b'(' => depth += 1,
                b']' | b'}' | b')' => depth -= 1,
                b',' if depth == 0 => {
                    parts.push(&input[start..i]);
                    start = i + 1;
                }
                _ => {}
            },
        }
        i += 1;
    }
    parts.push(&input[start..]);
    parts
}

fn parse_string(raw: &str, label: &str, key: &str) -> String {
    let raw = raw.trim();
    assert!(
        raw.len() >= 2 && raw.starts_with('"') && raw.ends_with('"'),
        "{label}: expected a double-quoted string for `{key}`, got `{raw}`"
    );
    let inner = &raw[1..raw.len() - 1];
    let mut out = String::new();
    let mut chars = inner.chars();
    while let Some(c) = chars.next() {
        match c {
            '\\' => match chars.next() {
                Some('"') => out.push('"'),
                Some('\\') => out.push('\\'),
                Some('n') => out.push('\n'),
                Some('t') => out.push('\t'),
                other => panic!("{label}: unsupported escape `\\{other:?}` in `{key}`"),
            },
            '"' => panic!("{label}: unescaped quote inside `{key}` value `{raw}`"),
            other => out.push(other),
        }
    }
    out
}

fn parse_string_array(raw: &str, label: &str, key: &str) -> Vec<String> {
    let raw = raw.trim();
    assert!(
        raw.starts_with('[') && raw.ends_with(']'),
        "{label}: expected an array for `{key}`, got `{raw}`"
    );
    let inner = &raw[1..raw.len() - 1].trim();
    if inner.is_empty() {
        return Vec::new();
    }
    let mut items = Vec::new();
    for part in split_top_level(inner) {
        let part = part.trim();
        assert!(
            !part.is_empty(),
            "{label}: empty element in array `{key}` value `{raw}`"
        );
        items.push(parse_string(part, label, key));
    }
    items
}

fn parse_inline_table(raw: &str, label: &str, key: &str) -> BTreeMap<String, String> {
    let raw = raw.trim();
    assert!(
        raw.starts_with('{') && raw.ends_with('}'),
        "{label}: unsupported dependency form for `{key}`: `{raw}` (expected an inline table)"
    );
    let inner = &raw[1..raw.len() - 1].trim();
    let mut fields = BTreeMap::new();
    if inner.is_empty() {
        return fields;
    }
    for part in split_top_level(inner) {
        let part = part.trim();
        assert!(
            !part.is_empty(),
            "{label}: empty entry in inline table for `{key}`"
        );
        let (field_key, field_value) = split_key_value(part).unwrap_or_else(|| {
            panic!("{label}: expected `key = value` inside inline table for `{key}`, got `{part}`")
        });
        assert!(
            !field_key.is_empty() && !field_value.is_empty(),
            "{label}: malformed entry `{part}` inside inline table for `{key}`"
        );
        fields.insert(field_key.to_string(), field_value.to_string());
    }
    fields
}

// ---------------------------------------------------------------------------
// Manifest policy model
// ---------------------------------------------------------------------------

#[derive(Debug, Clone)]
struct Dependency {
    name: String,
    path: Option<String>,
}

#[derive(Debug)]
struct Member {
    dir: String,
    package_name: String,
    deps: Vec<Dependency>,
    root_path: PathBuf,
}

struct WorkspacePolicy {
    root: PathBuf,
    members: Vec<String>,
    default_members: Vec<String>,
    exclude: Vec<String>,
    resolver: String,
    edition: String,
    dev_debug: String,
    release_lto: String,
}

fn normalize_path(path: &Path) -> PathBuf {
    let mut out = PathBuf::new();
    for component in path.components() {
        match component {
            Component::CurDir => {}
            Component::ParentDir => {
                out.pop();
            }
            other => out.push(other.as_os_str()),
        }
    }
    out
}

fn load_workspace() -> WorkspacePolicy {
    let root = repo_root();
    let label = "Cargo.toml";
    let source = fs::read_to_string(root.join("Cargo.toml"))
        .unwrap_or_else(|error| panic!("failed to read root Cargo.toml: {error}"));
    let manifest = Manifest::parse(&source, label);
    WorkspacePolicy {
        members: manifest.require_string_array("workspace", "members", label),
        default_members: manifest.require_string_array("workspace", "default-members", label),
        exclude: manifest.require_string_array("workspace", "exclude", label),
        resolver: manifest.require_string("workspace", "resolver", label),
        edition: manifest.require_string("workspace.package", "edition", label),
        dev_debug: manifest.require_string("profile.dev", "debug", label),
        release_lto: manifest.require_string("profile.release", "lto", label),
        root,
    }
}

fn parse_dependencies(manifest: &Manifest, label: &str) -> Vec<Dependency> {
    for section in manifest.tables.keys() {
        for prefix in [
            "dependencies.",
            "dev-dependencies.",
            "build-dependencies.",
        ] {
            assert!(
                !section.starts_with(prefix),
                "{label}: dependency subtable `[{section}]` is not supported by the policy reader; declare dependencies inline as `name = {{ ... }}`"
            );
        }
    }
    let mut deps = Vec::new();
    for section in ["dependencies", "dev-dependencies", "build-dependencies"] {
        let Some(table) = manifest.tables.get(section) else {
            continue;
        };
        for (name, raw) in table {
            let value = raw.trim();
            let path = if value.starts_with('{') {
                let fields = parse_inline_table(value, label, name);
                fields
                    .get("path")
                    .map(|raw_path| parse_string(raw_path, label, &format!("{name}.path")))
            } else {
                let _version = parse_string(value, label, name);
                None
            };
            deps.push(Dependency {
                name: name.clone(),
                path,
            });
        }
    }
    deps
}

fn load_members(workspace: &WorkspacePolicy) -> Vec<Member> {
    let mut members = Vec::new();
    for dir in &workspace.members {
        let member_root = normalize_path(&workspace.root.join(dir));
        let label = format!("{dir}/Cargo.toml");
        let source = fs::read_to_string(member_root.join("Cargo.toml")).unwrap_or_else(|error| {
            panic!("{label}: declared workspace member manifest is missing or unreadable: {error}")
        });
        let manifest = Manifest::parse(&source, &label);
        let package_name = manifest.require_string("package", "name", &label);
        let deps = parse_dependencies(&manifest, &label);
        members.push(Member {
            dir: dir.clone(),
            package_name,
            deps,
            root_path: member_root,
        });
    }
    members
}

/// Explicit DFS cycle detection. Returns the closed walk of the first cycle found.
fn find_cycle(graph: &BTreeMap<String, BTreeSet<String>>) -> Option<Vec<String>> {
    fn visit(
        node: &str,
        graph: &BTreeMap<String, BTreeSet<String>>,
        state: &mut BTreeMap<String, u8>,
        stack: &mut Vec<String>,
    ) -> Option<Vec<String>> {
        state.insert(node.to_string(), 1);
        stack.push(node.to_string());
        if let Some(neighbors) = graph.get(node) {
            for next in neighbors {
                match state.get(next).copied().unwrap_or(0) {
                    0 => {
                        if let Some(cycle) = visit(next, graph, state, stack) {
                            return Some(cycle);
                        }
                    }
                    1 => {
                        let position = stack
                            .iter()
                            .position(|entry| entry == next)
                            .expect("a node in the visiting state must be on the DFS stack");
                        let mut cycle: Vec<String> = stack[position..].to_vec();
                        cycle.push(next.clone());
                        return Some(cycle);
                    }
                    _ => {}
                }
            }
        }
        stack.pop();
        state.insert(node.to_string(), 2);
        None
    }

    let mut state: BTreeMap<String, u8> = BTreeMap::new();
    let mut stack: Vec<String> = Vec::new();
    for node in graph.keys() {
        if state.get(node).copied().unwrap_or(0) == 0 {
            if let Some(cycle) = visit(node, graph, &mut state, &mut stack) {
                return Some(cycle);
            }
        }
    }
    None
}

// ---------------------------------------------------------------------------
// Policy tests
// ---------------------------------------------------------------------------

#[test]
fn workspace_manifest_resolver_profiles_and_member_sets_are_policy_compliant() {
    let workspace = load_workspace();
    assert_eq!(
        workspace.resolver, "3",
        "workspace resolver must be `3` in root Cargo.toml `[workspace]`"
    );
    assert_eq!(
        workspace.edition, "2024",
        "workspace edition must be `2024` in root Cargo.toml `[workspace.package]`"
    );
    assert!(
        workspace.exclude.iter().any(|entry| entry == "gpui-memory-view"),
        "`[workspace] exclude` must contain `gpui-memory-view`, got {:?}",
        workspace.exclude
    );
    assert_eq!(
        workspace.dev_debug, "line-tables-only",
        "`[profile.dev] debug` must be `line-tables-only` for the compile-efficiency baseline"
    );
    assert_eq!(
        workspace.release_lto, "thin",
        "`[profile.release] lto` must be `thin` for the compile-efficiency baseline"
    );

    let members: BTreeSet<&str> = workspace.members.iter().map(String::as_str).collect();
    let defaults: BTreeSet<&str> = workspace
        .default_members
        .iter()
        .map(String::as_str)
        .collect();
    for member in &members {
        assert!(
            workspace.root.join(member).join("Cargo.toml").is_file(),
            "declared workspace member `{member}` has no Cargo.toml at `<root>/{member}/Cargo.toml`"
        );
        assert!(
            defaults.contains(member),
            "declared workspace member `{member}` is missing from `[workspace] default-members`"
        );
    }
    for default_member in &defaults {
        assert!(
            members.contains(default_member),
            "`[workspace] default-members` entry `{default_member}` is not a declared workspace member"
        );
    }
    assert!(
        workspace.root.join("Cargo.lock").is_file(),
        "Cargo.lock must exist at the repository root as committed lockfile evidence"
    );
}

#[test]
fn workspace_dependency_graph_is_acyclic_and_respects_adr003_boundaries() {
    let workspace = load_workspace();
    let members = load_members(&workspace);

    let member_dirs_by_root: BTreeMap<PathBuf, String> = members
        .iter()
        .map(|member| (member.root_path.clone(), member.dir.clone()))
        .collect();
    let member_names: BTreeSet<&str> = members
        .iter()
        .flat_map(|member| [member.dir.as_str(), member.package_name.as_str()])
        .collect();
    let mut graph: BTreeMap<String, BTreeSet<String>> = BTreeMap::new();
    for member in &members {
        graph.entry(member.dir.clone()).or_default();
    }

    for member in &members {
        for dependency in &member.deps {
            for heavy in HEAVY_CRATES {
                assert!(
                    dependency.name != *heavy,
                    "{}: direct dependency on heavy crate `{heavy}` is forbidden in FASE 1",
                    member.dir
                );
            }
            if ZERO_INTERNAL_DEPENDENCY_CRATES.contains(&member.dir.as_str()) {
                assert!(
                    !member_names.contains(dependency.name.as_str()),
                    "{}: ADR-003/ADR-016 requires zero internal dependencies, found `{}`",
                    member.dir,
                    dependency.name
                );
            }
            let Some(path) = &dependency.path else {
                continue;
            };
            let target_root = normalize_path(&member.root_path.join(path));
            let Some(target_dir) = member_dirs_by_root.get(&target_root) else {
                panic!(
                    "{}: path dependency `{}` = `{path}` does not resolve to a declared workspace member",
                    member.dir, dependency.name
                );
            };
            assert!(
                !ZERO_INTERNAL_DEPENDENCY_CRATES.contains(&member.dir.as_str()),
                "{}: ADR-003/ADR-016 requires zero internal dependencies, found path dependency `{}` -> `{target_dir}`",
                member.dir,
                dependency.name
            );
            graph
                .get_mut(&member.dir)
                .expect("every member has a graph node")
                .insert(target_dir.clone());
        }
    }

    if let Some(cycle) = find_cycle(&graph) {
        panic!(
            "workspace internal dependency graph contains a cycle: {}",
            cycle.join(" -> ")
        );
    }
}

#[test]
fn cycle_detector_flags_an_injected_cycle_and_accepts_a_dag() {
    let acyclic: BTreeMap<String, BTreeSet<String>> = BTreeMap::from([
        (
            "a".to_string(),
            BTreeSet::from(["b".to_string(), "c".to_string()]),
        ),
        ("b".to_string(), BTreeSet::from(["c".to_string()])),
        ("c".to_string(), BTreeSet::new()),
    ]);
    assert_eq!(
        find_cycle(&acyclic),
        None,
        "an acyclic graph must not report a cycle"
    );

    let cyclic: BTreeMap<String, BTreeSet<String>> = BTreeMap::from([
        ("a".to_string(), BTreeSet::from(["b".to_string()])),
        ("b".to_string(), BTreeSet::from(["c".to_string()])),
        ("c".to_string(), BTreeSet::from(["a".to_string()])),
    ]);
    let cycle = find_cycle(&cyclic).expect("an injected cycle must be detected");
    assert_eq!(
        cycle,
        vec![
            "a".to_string(),
            "b".to_string(),
            "c".to_string(),
            "a".to_string()
        ],
        "cycle must be reported as a closed walk through all cyclic nodes"
    );
}

#[test]
fn manifest_parser_accepts_multiple_bin_targets_without_false_duplicate_keys() {
    let label = "rhizoma-cli/Cargo.toml";
    let source = concat!(
        "[package]\n",
        "name = \"rhizoma-cli\"\n",
        "version = \"0.1.0\"\n",
        "edition.workspace = true\n",
        "\n",
        "[[bin]]\n",
        "name = \"rhiz\"\n",
        "path = \"src/main.rs\"\n",
        "\n",
        "# Audited legacy alias: the same binary under its pre-rename name.\n",
        "[[bin]]\n",
        "name = \"jai-ctx\"\n",
        "path = \"src/main.rs\"\n",
        "\n",
        "[dependencies]\n",
        "rhizoma-domain = { path = \"../rhizoma-domain\" }\n",
    );
    let manifest = Manifest::parse(source, label);
    assert_eq!(
        manifest.require_string("package", "name", label),
        "rhizoma-cli",
        "scalar tables must still parse alongside array-of-tables entries"
    );
    let bins = manifest.array_table("bin");
    assert_eq!(
        bins.len(),
        2,
        "every `[[bin]]` header must start a fresh table instance, got {bins:?}"
    );
    let bin_field = |entry: &BTreeMap<String, String>, key: &str| {
        parse_string(
            entry
                .get(key)
                .unwrap_or_else(|| panic!("{label}: `[[bin]]` entry is missing `{key}`")),
            label,
            &format!("bin.{key}"),
        )
    };
    let names: Vec<String> = bins.iter().map(|entry| bin_field(entry, "name")).collect();
    assert_eq!(
        names,
        vec!["rhiz".to_string(), "jai-ctx".to_string()],
        "each `[[bin]]` entry keeps its own keys"
    );
    for entry in bins {
        assert_eq!(bin_field(entry, "path"), "src/main.rs");
    }
    let deps = parse_dependencies(&manifest, label);
    assert_eq!(
        deps.len(),
        1,
        "tables declared after an array-of-tables section must still be read"
    );
    assert_eq!(deps[0].name, "rhizoma-domain");
    assert_eq!(deps[0].path.as_deref(), Some("../rhizoma-domain"));
}

#[test]
#[should_panic(expected = "duplicate key `name` in table `[package]`")]
fn manifest_parser_still_refuses_duplicate_keys_within_a_scalar_table() {
    let source = "[package]\nname = \"first\"\nname = \"second\"\n";
    let _ = Manifest::parse(source, "duplicate-scalar/Cargo.toml");
}

#[test]
#[should_panic(expected = "duplicate key `name` in table `[[bin]]`")]
fn manifest_parser_still_refuses_duplicate_keys_within_one_array_of_tables_entry() {
    let source = "[[bin]]\nname = \"rhiz\"\nname = \"jai-ctx\"\n";
    let _ = Manifest::parse(source, "duplicate-bin/Cargo.toml");
}

#[test]
fn gitignore_ignores_target_and_preserves_the_committed_lockfile() {
    let root = repo_root();
    let source = fs::read_to_string(root.join(".gitignore"))
        .expect("repository root .gitignore must be readable");
    let entries: Vec<&str> = source
        .lines()
        .map(str::trim)
        .filter(|line| !line.is_empty() && !line.starts_with('#'))
        .collect();
    assert!(
        entries.contains(&"/target/"),
        ".gitignore must ignore `/target/` so build artifacts are never tracked"
    );
    for entry in &entries {
        assert!(
            *entry != "Cargo.lock"
                && *entry != "/Cargo.lock"
                && *entry != "*.lock"
                && *entry != "*.lock/",
            ".gitignore must not ignore Cargo.lock (committed lockfile evidence), found `{entry}`"
        );
    }
}
