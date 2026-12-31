//! Exercise Cargo's actual incremental tracking in a disposable, dependency-free package.
use std::fs;
use std::process::Command;

#[test]
fn packed_ref_is_fresh_until_the_branch_moves() {
    let tmp = tempfile::tempdir().unwrap();
    let root = tmp.path();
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
