//! Exercise Cargo's actual incremental tracking in a disposable, dependency-free package.
use std::fs;
use std::process::Command;

#[test]
fn packed_ref_is_fresh_until_the_branch_moves() {
    let tmp = tempfile::tempdir().unwrap();
    let root = tmp.path();
    write_project(root);
    let hide_checkout = std::cell::Cell::new(false);
    let run = |program: &str, args: &[&str]| {
        let mut command = Command::new(program);
        if hide_checkout.get() && program == env!("CARGO") {
            // Make Git discovery fail without changing the compiler's PATH.
            command.env("GIT_CEILING_DIRECTORIES", root.canonicalize().unwrap());
        }
        let output = command
            .args(args)
            .current_dir(root)
            .env("CARGO_TARGET_DIR", root.join("target"))
            .env("GIT_CONFIG_GLOBAL", root.join("no-global-config"))
            .env("GIT_CONFIG_NOSYSTEM", "1")
            .env_remove("GIT_DIR")
            .env_remove("GIT_WORK_TREE")
            .env_remove("GIT_INDEX_FILE")
            .output()
            .unwrap();
        let stderr = String::from_utf8_lossy(&output.stderr).into_owned();
        assert!(output.status.success(), "{stderr}");
        (
            String::from_utf8(output.stdout).unwrap().trim().to_owned(),
            stderr,
        )
    };
    let build = || {
        run(
            env!("CARGO"),
            &[
                "run",
                "--offline",
                "--verbose",
                "--manifest-path",
                "app/Cargo.toml",
            ],
        )
    };
    let git = |args: &[&str]| run("git", args).0;
    let commit = || {
        git(&[
            "-c",
            "user.name=fixture",
            "-c",
            "user.email=test@example.invalid",
            "commit",
            "--allow-empty",
            "-qm",
            "sample",
        ]);
        format!("v3.2.1+{}", git(&["rev-parse", "HEAD"]))
    };
    git(&["init", "-q", "-b", "test/topic"]);
    git(&["init", "-q", "other"]);
    git(&[
        "-C",
        "other",
        "-c",
        "user.name=other",
        "-c",
        "user.email=test@example.invalid",
        "commit",
        "--allow-empty",
        "-qm",
        "foreign",
    ]);
    // Simulate building from a hook in another checkout using Cargo's test-only config.
    fs::create_dir(root.join(".cargo")).unwrap();
    fs::write(
        root.join(".cargo/config.toml"),
        r#"[env]
GIT_DIR = { value = "other/.git", relative = true, force = true }
GIT_WORK_TREE = { value = "other", relative = true, force = true }
"#,
    )
    .unwrap();
    let first = commit();
    git(&["pack-refs", "--all"]);
    assert_eq!(build().0, first);
    assert!(build().1.contains("Fresh probe"));
    let second = commit();
    assert_ne!(first, second);
    assert_eq!(build().0, second);
    hide_checkout.set(true);
    commit();
    assert_eq!(build().0, "v3.2.1+unknown");
    hide_checkout.set(false);
    let restored = commit();
    assert_eq!(build().0, restored);
}

fn write_project(root: &std::path::Path) {
    fs::create_dir_all(root.join("app/src")).unwrap();
    fs::write(root.join("CHANGELOG.md"), "## [3.2.1] - 2026-01-01\n").unwrap();
    fs::write(root.join("app/build.rs"), include_str!("../build.rs")).unwrap();
    fs::write(
        root.join("app/Cargo.toml"),
        "[package]\nname='probe'\nversion='0.1.0'\nedition='2024'\n",
    )
    .unwrap();
    fs::write(
        root.join("app/src/main.rs"),
        r#"fn main(){println!("{}",env!("RHIZOMA_BUILD_ID"));}"#,
    )
    .unwrap();
}

fn probe(root: &std::path::Path) -> String {
    let output = Command::new(env!("CARGO"))
        .current_dir(root)
        .env("CARGO_TARGET_DIR", root.join("target"))
        .args([
            "run",
            "--offline",
            "--quiet",
            "--manifest-path",
            "app/Cargo.toml",
        ])
        .output()
        .unwrap();
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    String::from_utf8(output.stdout).unwrap().trim().into()
}

fn git_command(root: &std::path::Path) -> Command {
    let mut command = Command::new("git");
    command
        .current_dir(root)
        .env_clear()
        .env("PATH", std::env::var_os("PATH").unwrap())
        .env("LC_ALL", "C")
        .env("GIT_CONFIG_GLOBAL", root.join("no-global-config"))
        .env("GIT_CONFIG_NOSYSTEM", "1");
    command
}

fn fixture_git(root: &std::path::Path, args: &[&str]) -> String {
    let result = git_command(root)
        .args([
            "-c",
            "user.name=fixture",
            "-c",
            "user.email=test@example.invalid",
        ])
        .args(args)
        .output()
        .unwrap();
    assert!(
        result.status.success(),
        "{}",
        String::from_utf8_lossy(&result.stderr)
    );
    String::from_utf8(result.stdout).unwrap().trim().into()
}

#[test]
fn first_dated_release_skips_numbered_unreleased_and_malformed_headings() {
    let tmp = tempfile::tempdir().unwrap();
    let root = tmp.path();
    write_project(root);
    let log = root.join("CHANGELOG.md");
    let invalid = "## Unreleased\n## [9.0.0] - Unreleased\n## [8.0.0] - 2025-02-29\n## [7.0.0] - 2100-02-29\n## [6.0.0] - 2024-04-31\n## [5.0.0] - 2024-13-01\n## [4.1] - 2025-01-01\n## [3.0.x] - 2025-01-01\n## [2.4.0] - 2025-01-01 suffix\n";
    fs::write(&log, invalid).unwrap();
    assert_eq!(probe(root), "vunknown+unknown");
    fs::write(
        &log,
        format!("{invalid}## [2.1.0] - 2024-02-29\n## [2.0.0] - 2024-01-01\n"),
    )
    .unwrap();
    assert_eq!(probe(root), "v2.1.0+unknown");
}

#[test]
fn archive_discovers_new_checkout_without_using_a_parent_repository() {
    let tmp = tempfile::tempdir().unwrap();
    fixture_git(tmp.path(), &["init", "-q"]);
    fixture_git(tmp.path(), &["commit", "--allow-empty", "-qm", "unrelated"]);
    let root = tmp.path().join("source");
    write_project(&root);
    assert_eq!(probe(&root), "v3.2.1+unknown");
    fixture_git(&root, &["init", "-q"]);
    fixture_git(&root, &["commit", "--allow-empty", "-qm", "first"]);
    assert_eq!(
        probe(&root),
        format!("v3.2.1+{}", fixture_git(&root, &["rev-parse", "HEAD"]))
    );
}

#[test]
fn reftable_branch_moves_in_primary_and_linked_checkouts() {
    let tmp = tempfile::tempdir().unwrap();
    let root = tmp.path().join("primary");
    write_project(&root);
    let init = git_command(&root)
        .args(["init", "-q", "--ref-format=reftable"])
        .output()
        .unwrap();
    if !init.status.success() {
        let reason = String::from_utf8_lossy(&init.stderr);
        assert!(
            reason.contains("unknown option") && reason.contains("ref-format"),
            "{reason}"
        );
        eprintln!("Git lacks --ref-format: reftable check skipped");
        return;
    }
    fixture_git(&root, &["add", "CHANGELOG.md", "app"]);
    fixture_git(&root, &["commit", "-qm", "initial"]);
    let linked = tmp.path().join("linked");
    fixture_git(
        &root,
        &[
            "worktree",
            "add",
            "-q",
            "-b",
            "second",
            linked.to_str().unwrap(),
        ],
    );
    for dir in [&root, &linked] {
        let first = probe(dir);
        assert_eq!(
            first,
            format!("v3.2.1+{}", fixture_git(dir, &["rev-parse", "HEAD"]))
        );
        fixture_git(dir, &["commit", "--allow-empty", "-qm", "next"]);
        let expected = format!("v3.2.1+{}", fixture_git(dir, &["rev-parse", "HEAD"]));
        assert_ne!(first, expected);
        assert_eq!(probe(dir), expected);
    }
    fixture_git(&linked, &["checkout", "-q", "--detach", "HEAD~"]);
    assert_eq!(
        probe(&linked),
        format!("v3.2.1+{}", fixture_git(&linked, &["rev-parse", "HEAD"]))
    );
}
