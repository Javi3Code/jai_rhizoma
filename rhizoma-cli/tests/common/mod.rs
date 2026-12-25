//! Shared harness of the `rhiz` contract tests: a hermetic sandbox per test,
//! the built binary and one helper that runs it with a clean environment.
//!
//! The sandbox lives in the system temp directory and is removed on drop; the
//! child environment is stripped of every `RHIZOMA_*`, `JAI_CTX_*`, `NAN_*`
//! and `SMART_RETRIEVAL_*` variable and points `HOME` at the sandbox so a
//! developer's own settings chain can never leak into a test.

#![allow(dead_code)]

use std::fs;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::atomic::{AtomicU64, Ordering};

static COUNTER: AtomicU64 = AtomicU64::new(0);

/// A hermetic sandbox: root directory, fake home and the canonical store path.
pub struct Sandbox {
    pub root: PathBuf,
    pub home: PathBuf,
    pub store: PathBuf,
}

impl Sandbox {
    /// Creates a fresh sandbox under the system temp directory.
    pub fn new(tag: &str) -> Self {
        let mut chosen = None;
        for _ in 0..64 {
            let candidate = std::env::temp_dir().join(format!(
                "rhiz-cli-{tag}-{}-{}",
                std::process::id(),
                COUNTER.fetch_add(1, Ordering::SeqCst)
            ));
            if fs::create_dir_all(&candidate).is_ok() {
                chosen = Some(candidate);
                break;
            }
        }
        let root = chosen.expect("could not create the test sandbox");
        let home = root.join("home");
        fs::create_dir_all(&home).expect("could not create the sandbox home");
        let store = root.join("store.sqlite3");
        Self { root, home, store }
    }

    /// A path inside the sandbox.
    pub fn path(&self, name: &str) -> PathBuf {
        self.root.join(name)
    }

    /// The canonical store path as a string.
    pub fn store_str(&self) -> String {
        self.store.display().to_string()
    }

    /// Writes a file inside the sandbox and returns its path.
    pub fn write(&self, name: &str, contents: &str) -> PathBuf {
        let path = self.path(name);
        if let Some(parent) = path.parent() {
            fs::create_dir_all(parent).expect("could not create the sandbox directory");
        }
        fs::write(&path, contents).expect("could not write the sandbox file");
        path
    }

    /// Reads a file inside the sandbox.
    pub fn read(&self, name: &str) -> String {
        fs::read_to_string(self.path(name)).expect("could not read the sandbox file")
    }
}

impl Drop for Sandbox {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.root);
    }
}

/// The result of one `rhiz` invocation.
pub struct Run {
    pub code: i32,
    pub stdout: String,
    pub stderr: String,
}

impl Run {
    /// Parses stdout as the one JSON document the CLI contract promises.
    pub fn json(&self) -> serde_json::Value {
        serde_json::from_str(self.stdout.trim()).unwrap_or_else(|error| {
            panic!(
                "stdout is not one JSON document ({error}): {:?}\nstderr: {:?}",
                self.stdout, self.stderr
            )
        })
    }

    /// Every stdout line parsed as one JSON document (`search --batch`).
    pub fn json_lines(&self) -> Vec<serde_json::Value> {
        self.stdout
            .lines()
            .map(|line| serde_json::from_str(line).expect("each stdout line is a JSON document"))
            .collect()
    }

    /// Asserts the documented success shape: exit 0, one JSON document, empty stderr.
    pub fn expect_ok(&self) -> serde_json::Value {
        assert_eq!(
            self.code, 0,
            "expected exit 0, got {}\nstdout: {}\nstderr: {}",
            self.code, self.stdout, self.stderr
        );
        assert!(
            self.stderr.is_empty(),
            "expected empty stderr on success, got {:?}",
            self.stderr
        );
        self.json()
    }

    /// Asserts the documented runtime refusal shape: exit 1, empty stdout,
    /// `rhiz: ` on stderr, and returns the stderr text.
    pub fn expect_error(&self) -> String {
        assert_eq!(
            self.code, 1,
            "expected exit 1, got {}\nstdout: {}\nstderr: {}",
            self.code, self.stdout, self.stderr
        );
        assert!(
            self.stdout.is_empty(),
            "a runtime refusal leaves stdout empty, got {:?}",
            self.stdout
        );
        assert!(
            self.stderr.starts_with("rhiz: "),
            "a runtime refusal starts with `rhiz: `, got {:?}",
            self.stderr
        );
        self.stderr.clone()
    }

    /// Asserts the documented usage refusal shape: exit 2, empty stdout.
    pub fn expect_usage(&self) -> String {
        assert_eq!(
            self.code, 2,
            "expected exit 2, got {}\nstdout: {}\nstderr: {}",
            self.code, self.stdout, self.stderr
        );
        assert!(
            self.stdout.is_empty(),
            "a usage refusal leaves stdout empty, got {:?}",
            self.stdout
        );
        self.stderr.clone()
    }
}

/// The built `rhiz` binary.
///
/// Cargo sets `CARGO_BIN_EXE_rhiz` when the package declares the `rhiz` binary
/// target; until the manifest carries that line the auto-detected binary name
/// is the package name, so the helper looks for both next to the test binary.
pub fn rhiz_bin() -> PathBuf {
    if let Some(path) = option_env!("CARGO_BIN_EXE_rhiz") {
        let candidate = PathBuf::from(path);
        if candidate.is_file() {
            return candidate;
        }
    }
    let exe = std::env::current_exe().expect("the test executable path");
    for ancestor in exe.ancestors() {
        for name in ["rhiz", "rhizoma-cli"] {
            let candidate = ancestor.join(name);
            if candidate.is_file() {
                return candidate;
            }
        }
    }
    if let Some(manifest) = option_env!("CARGO_MANIFEST_DIR") {
        let target = PathBuf::from(manifest)
            .join("..")
            .join("target")
            .join("debug");
        for name in ["rhiz", "rhizoma-cli"] {
            let candidate = target.join(name);
            if candidate.is_file() {
                return candidate;
            }
        }
    }
    panic!(
        "the rhiz binary was not built next to {}; declare `[[bin]] name = \"rhiz\"` in \
         rhizoma-cli/Cargo.toml",
        exe.display()
    );
}

fn hermetic_key(key: &str) -> bool {
    ["RHIZOMA_", "JAI_CTX_", "NAN_", "SMART_RETRIEVAL_"]
        .iter()
        .any(|prefix| key.starts_with(prefix))
}

fn base_command(sandbox: &Sandbox, args: &[&str], env: &[(&str, &str)]) -> Command {
    let mut command = Command::new(rhiz_bin());
    command.args(args);
    for (key, _) in std::env::vars() {
        if hermetic_key(&key) {
            command.env_remove(key);
        }
    }
    command.env("HOME", &sandbox.home);
    for (key, value) in env {
        command.env(key, value);
    }
    command.current_dir(&sandbox.root);
    command
}

fn finish(mut child: std::process::Child, stdin: Option<&str>) -> Run {
    if let Some(text) = stdin {
        if let Some(mut pipe) = child.stdin.take() {
            pipe.write_all(text.as_bytes())
                .expect("could not write stdin");
        }
    }
    let output = child.wait_with_output().expect("the CLI did not run");
    Run {
        code: output.status.code().unwrap_or(-1),
        stdout: String::from_utf8_lossy(&output.stdout).into_owned(),
        stderr: String::from_utf8_lossy(&output.stderr).into_owned(),
    }
}

/// Runs the CLI with no stdin and no environment override.
pub fn run(sandbox: &Sandbox, args: &[&str]) -> Run {
    run_full(sandbox, args, &[], None)
}

/// Runs the CLI with environment overrides and no stdin.
pub fn run_env(sandbox: &Sandbox, args: &[&str], env: &[(&str, &str)]) -> Run {
    run_full(sandbox, args, env, None)
}

/// Runs the CLI with piped stdin and no environment override.
pub fn run_stdin(sandbox: &Sandbox, args: &[&str], stdin: &str) -> Run {
    run_full(sandbox, args, &[], Some(stdin))
}

/// Runs the CLI with environment overrides and piped stdin.
pub fn run_stdin_env(sandbox: &Sandbox, args: &[&str], env: &[(&str, &str)], stdin: &str) -> Run {
    run_full(sandbox, args, env, Some(stdin))
}

/// Runs the CLI with environment overrides and piped stdin.
pub fn run_full(
    sandbox: &Sandbox,
    args: &[&str],
    env: &[(&str, &str)],
    stdin: Option<&str>,
) -> Run {
    let mut command = base_command(sandbox, args, env);
    if stdin.is_some() {
        command.stdin(Stdio::piped());
    } else {
        command.stdin(Stdio::null());
    }
    command.stdout(Stdio::piped()).stderr(Stdio::piped());
    let child = command.spawn().expect("could not spawn the rhiz binary");
    finish(child, stdin)
}

/// Starts the CLI as a long-running child with piped stdout and stderr.
pub fn spawn_child(sandbox: &Sandbox, args: &[&str], env: &[(&str, &str)]) -> std::process::Child {
    let mut command = base_command(sandbox, args, env);
    command
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());
    command.spawn().expect("could not spawn the rhiz binary")
}

/// The path a `rhiz remember` call writes its undo journal to.
pub fn undo_journal(store: &Path) -> PathBuf {
    PathBuf::from(format!("{}.undo.jsonl", store.display()))
}
