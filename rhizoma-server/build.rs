use std::{fs, path::Path, process::Command};

fn git(args: &[&str]) -> Option<String> {
    let output = Command::new("git")
        .env_remove("GIT_DIR")
        .env_remove("GIT_WORK_TREE")
        .env_remove("GIT_COMMON_DIR")
        .env_remove("GIT_OBJECT_DIRECTORY")
        .env_remove("GIT_INDEX_FILE")
        .args(args)
        .output()
        .ok()?;
    output
        .status
        .success()
        .then(|| String::from_utf8_lossy(&output.stdout).trim().to_owned())
}

fn revision() -> Option<String> {
    // Never attribute an unpacked source archive to an enclosing repository.
    if !Path::new("../.git").exists() {
        return None;
    }
    let mut paths = vec!["HEAD".to_owned(), "packed-refs".to_owned()];
    if let Some(branch) = git(&["symbolic-ref", "-q", "HEAD"]) {
        paths.push(branch);
    }
    for name in paths {
        let path = git(&["rev-parse", "--git-path", &name])?;
        // A packed branch can become loose without HEAD or packed-refs changing.
        if name == "packed-refs" && !Path::new(&path).exists() {
            continue;
        }
        if let Some(existing) = Path::new(&path).ancestors().find(|p| p.exists()) {
            println!("cargo:rerun-if-changed={}", existing.display());
        }
    }
    git(&["rev-parse", "--verify", "HEAD"])
}

fn main() {
    println!("cargo:rerun-if-changed=../CHANGELOG.md");
    let log = fs::read_to_string("../CHANGELOG.md").unwrap_or_default();
    // Release heading: ## [X.Y.Z] - YYYY-MM-DD. Skip Unreleased.
    let release = log
        .lines()
        .find_map(|line| {
            let (version, _) = line.strip_prefix("## [")?.split_once("] - ")?;
            version
                .starts_with(|c: char| c.is_ascii_digit())
                .then_some(version)
        })
        .unwrap_or("unknown");
    if release == "unknown" {
        println!("cargo:warning=no release heading found in CHANGELOG.md");
    }
    let commit = revision().unwrap_or_else(|| {
        if Path::new("../.git").exists() {
            // Deliberately keep only failed checkout discovery stale. Git can
            // recover without any file or PATH change (including worktrees).
            println!("cargo:warning=Git revision unavailable; retrying on next build");
            println!("cargo:rerun-if-changed=../.git/rhizoma-retry-missing-revision");
        }
        "unknown".into()
    });
    println!("cargo:rustc-env=RHIZOMA_BUILD_ID=v{release}+{commit}");
}
