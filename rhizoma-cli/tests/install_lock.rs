//! Exercise both installer build routes without downloads or real installs.
#![cfg(unix)]

mod common;
use std::{fs, os::unix::fs::PermissionsExt, path::Path, process::Command};

#[test]
fn install_requires_the_committed_lock_even_with_cache_population() {
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).parent().unwrap();
    for (online, args) in [
        (false, "build --release --offline --locked"),
        (true, "build --release --locked"),
    ] {
        let tmp = common::Sandbox::new("installer-lock");
        let home = &tmp.home;
        let cargo = home.join("cargo");
        fs::write(
            &cargo,
            "#!/bin/sh\nprintf '%s' \"$*\" > \"$HOME/args\"\nexit 42\n",
        )
        .unwrap();
        fs::set_permissions(&cargo, fs::Permissions::from_mode(0o755)).unwrap();
        let mut command = Command::new("bash");
        command
            .env_clear()
            .env("HOME", home)
            .env("PATH", format!("{}:/usr/bin:/bin", home.display()))
            .env("CARGO_TARGET_DIR", home.join("target"))
            .arg(root.join("install.sh"))
            .arg("--prefix")
            .arg(home.join("bin"));
        if online {
            command.arg("--allow-online-fetch");
        }
        let failed = command.output().unwrap();
        assert_eq!(failed.status.code(), Some(1));
        assert!(!failed.stderr.is_empty());
        assert_eq!(fs::read_to_string(home.join("args")).unwrap(), args);
        fs::remove_file(home.join("args")).unwrap();
        let dry = command.arg("--dry-run").output().unwrap();
        assert!(
            dry.status.success(),
            "{}",
            String::from_utf8_lossy(&dry.stderr)
        );
        assert!(String::from_utf8_lossy(&dry.stdout).contains(&format!("would run cargo {args}")));
        assert!(!home.join("args").exists());
        for name in ["rhiz", "jai-ctx", "rhizoma-mcp"] {
            assert!(!home.join("bin").join(name).exists());
        }
    }
}
