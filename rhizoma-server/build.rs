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
        // Missing inputs keep archive builds eligible for discovery on the
        // next run. Do not recursively watch a populated checkout directory.
        println!("cargo:rerun-if-changed=../.git");
        return None;
    }
    // A linked worktree stores its HEAD locally, but its branch tip in
    // the common reference database. Both tables can advance independently.
    let common = git(&["rev-parse", "--git-common-dir"])?;
    let local = git(&["rev-parse", "--git-dir"])?;
    for dir in [&common, &local] {
        let table = Path::new(dir).join("reftable/tables.list");
        if table.is_file() {
            println!("cargo:rerun-if-changed={}", table.display());
        }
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

// The changelog is newest first. A version alone does not mean published.
fn release_heading(line: &str) -> Option<&str> {
    let (version, date) = line.strip_prefix("## [")?.split_once("] - ")?;
    let mut components = version.split('.');
    for _ in 0..3 {
        let part = components.next()?;
        if part.is_empty()
            || !part.bytes().all(|c| c.is_ascii_digit())
            || (part.len() > 1 && part.starts_with('0'))
        {
            return None;
        }
    }
    if components.next().is_some() || date.len() != 10 {
        return None;
    }
    let mut fields = date.split('-');
    let mut number = |width| {
        let field = fields.next()?;
        if field.len() != width || !field.bytes().all(|c| c.is_ascii_digit()) {
            return None;
        }
        field.parse::<u32>().ok()
    };
    let (year, month, day) = (number(4)?, number(2)?, number(2)?);
    let last_day = match month {
        2 if year % 4 == 0 && (year % 100 != 0 || year % 400 == 0) => 29,
        2 => 28,
        4 | 6 | 9 | 11 => 30,
        1..=12 => 31,
        _ => return None,
    };
    (year > 0 && (1..=last_day).contains(&day)).then_some(version)
}

fn main() {
    println!("cargo:rerun-if-changed=../CHANGELOG.md");
    let log = fs::read_to_string("../CHANGELOG.md").unwrap_or_default();
    let release = log.lines().find_map(release_heading).unwrap_or("unknown");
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
