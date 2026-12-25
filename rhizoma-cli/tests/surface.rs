//! Contract tests of the `rhiz` surface itself: verb/help parity for the
//! fourteen audited verbs plus the three additive multi-agent verbs (FASE 7
//! T3) and the additive migration pipeline verb (FASE 9 T1), exit codes
//! 0/1/2, one JSON document on stdout and the rule that no credential is ever
//! printed.

mod common;

use common::{Sandbox, run as rhiz_run, run_env, run_stdin_env};

/// The fourteen audited verbs plus the three additive multi-agent verbs and
/// the additive FASE 9 migration pipeline verb.
const VERBS: [&str; 18] = [
    "search",
    "context",
    "remember",
    "migrate",
    "migrate-rust",
    "export-view",
    "backup",
    "restore",
    "cache",
    "envelope",
    "doctor",
    "init",
    "studio",
    "capabilities",
    "gaia",
    "agents",
    "workspaces",
    "shares",
];

#[test]
fn global_help_lists_every_audited_verb() {
    let sandbox = Sandbox::new("help");
    let run = rhiz_run(&sandbox, &["--help"]);
    assert_eq!(run.code, 0, "help exits 0");
    assert!(run.stderr.is_empty());
    for verb in VERBS {
        assert!(
            run.stdout.contains(&format!("  {verb}")),
            "--help must document the verb {verb}:\n{}",
            run.stdout
        );
    }
}

#[test]
fn global_help_lists_every_audited_subcommand() {
    let sandbox = Sandbox::new("help-subs");
    let help = rhiz_run(&sandbox, &["--help"]).stdout;
    let expected = [
        ("cache", "stats"),
        ("cache", "verify"),
        ("cache", "compact"),
        ("cache", "reset"),
        ("envelope", "merge"),
        ("gaia", "provision"),
        ("gaia", "run"),
        ("gaia", "review"),
        ("gaia", "cure"),
        ("gaia", "reorder"),
        ("gaia", "purge"),
        ("gaia", "restore"),
        ("gaia", "expire"),
        ("gaia", "status"),
        ("gaia", "trace"),
        ("gaia", "cron"),
    ];
    for (verb, operation) in expected {
        assert!(
            help.contains(verb) && help.contains(operation),
            "the help text must document `{verb} {operation}`:\n{help}"
        );
    }
}

#[test]
fn help_documents_the_gaia_caretaker_surface_and_its_opt_in_gate() {
    let sandbox = Sandbox::new("help-gaia-gate");
    for args in [vec!["--help"], vec!["gaia", "--help"]] {
        let run = rhiz_run(&sandbox, &args);
        assert_eq!(run.code, 0, "stderr: {}", run.stderr);
        let help = &run.stdout;
        assert!(
            !help.contains("unavailability in this build"),
            "the stale Gaia unavailability note must be gone:\n{help}"
        );
        assert!(
            !help.contains("land in FASE 5"),
            "the stale FASE 5 deferral must be gone:\n{help}"
        );
        assert!(
            help.contains("gaiaEnabled") && help.contains("RHIZOMA_GAIA_ENABLED"),
            "the help must state the gaiaEnabled / RHIZOMA_GAIA_ENABLED opt-in gate:\n{help}"
        );
        for operation in [
            "provision",
            "run",
            "review",
            "cure",
            "reorder",
            "purge",
            "restore",
            "expire",
            "status",
            "trace",
            "cron",
        ] {
            assert!(
                help.contains(&format!("rhiz gaia {operation}"))
                    || (help.contains("provision") && help.contains(operation)),
                "the help must describe `rhiz gaia {operation}`:\n{help}"
            );
        }
    }
}

#[test]
fn every_verb_has_its_own_help() {
    let sandbox = Sandbox::new("verb-help");
    for verb in VERBS {
        let run = rhiz_run(&sandbox, &[verb, "--help"]);
        assert_eq!(
            run.code, 0,
            "`{verb} --help` exits 0, stderr: {}",
            run.stderr
        );
        assert!(
            run.stdout.starts_with(&format!("rhiz {verb} -- ")),
            "`{verb} --help` starts with its own header:\n{}",
            run.stdout
        );
        assert!(
            run.stdout.contains("EXIT CODES"),
            "`{verb} --help` carries the exit-code contract:\n{}",
            run.stdout
        );
    }
}

#[test]
fn every_subcommand_has_help_through_its_verb() {
    let sandbox = Sandbox::new("sub-help");
    let cases: [(&str, &str); 8] = [
        ("cache", "stats"),
        ("cache", "reset"),
        ("envelope", "merge"),
        ("gaia", "provision"),
        ("gaia", "cron"),
        ("gaia", "trace"),
        ("gaia", "restore"),
        ("gaia", "run"),
    ];
    for (verb, operation) in cases {
        let run = rhiz_run(&sandbox, &[verb, operation, "--help"]);
        assert_eq!(
            run.code, 0,
            "`{verb} {operation} --help` exits 0, stderr: {}",
            run.stderr
        );
        assert!(run.stdout.contains(operation));
    }
}

#[test]
fn unknown_command_is_a_usage_error() {
    let sandbox = Sandbox::new("unknown");
    let run = rhiz_run(&sandbox, &["frobnicate"]);
    let stderr = run.expect_usage();
    assert!(stderr.contains("unknown command"), "{stderr}");
    assert!(stderr.contains("--help"), "{stderr}");
}

#[test]
fn missing_command_is_a_usage_error() {
    let sandbox = Sandbox::new("missing");
    let stderr = rhiz_run(&sandbox, &[]).expect_usage();
    assert!(stderr.contains("missing command"), "{stderr}");
}

#[test]
fn unknown_option_is_a_usage_error() {
    let sandbox = Sandbox::new("unknown-option");
    let stderr = rhiz_run(&sandbox, &["search", "--nope", "1"]).expect_usage();
    assert!(stderr.contains("unknown option --nope"), "{stderr}");
}

#[test]
fn an_option_without_its_value_is_a_usage_error() {
    let sandbox = Sandbox::new("missing-value");
    let stderr = rhiz_run(&sandbox, &["search", "--query"]).expect_usage();
    assert!(stderr.contains("--query requires a value"), "{stderr}");
}

#[test]
fn a_repeated_single_value_option_is_a_usage_error() {
    let sandbox = Sandbox::new("repeated");
    let stderr = rhiz_run(&sandbox, &["doctor", "--store", "a", "--store", "b"]).expect_usage();
    assert!(stderr.contains("unknown option --store"), "{stderr}");
    let stderr = rhiz_run(&sandbox, &["search", "--query", "a", "--query", "b"]).expect_usage();
    assert!(stderr.contains("may be given once"), "{stderr}");
}

#[test]
fn a_positional_arity_violation_is_a_usage_error() {
    let sandbox = Sandbox::new("arity");
    let stderr = rhiz_run(&sandbox, &["restore"]).expect_usage();
    assert!(
        stderr.contains("restore expects 1 positional argument"),
        "{stderr}"
    );
    let stderr = rhiz_run(&sandbox, &["envelope", "merge", "only-one"]).expect_usage();
    assert!(
        stderr.contains("envelope merge expects 2 positional argument"),
        "{stderr}"
    );
    let stderr = rhiz_run(&sandbox, &["remember", "body", "--content", "both"]).expect_usage();
    assert!(stderr.contains("not both"), "{stderr}");
}

#[test]
fn a_verb_with_subcommands_requires_one() {
    let sandbox = Sandbox::new("op-required");
    let stderr = rhiz_run(&sandbox, &["cache"]).expect_usage();
    assert!(stderr.contains("cache requires an operation"), "{stderr}");
    let stderr = rhiz_run(&sandbox, &["cache", "scrub", "path"]).expect_usage();
    assert!(stderr.contains("unknown operation"), "{stderr}");
    let stderr = rhiz_run(&sandbox, &["envelope", "split", "a", "b"]).expect_usage();
    assert!(stderr.contains("unknown operation"), "{stderr}");
    let stderr = rhiz_run(&sandbox, &["gaia", "meddle"]).expect_usage();
    assert!(stderr.contains("unknown operation"), "{stderr}");
}

#[test]
fn an_out_of_range_option_value_is_a_usage_error() {
    let sandbox = Sandbox::new("range");
    let stderr = rhiz_run(&sandbox, &["search", "--query", "x", "--top-k", "0"]).expect_usage();
    assert!(stderr.contains("within 1..=100"), "{stderr}");
    let stderr = rhiz_run(&sandbox, &["studio", "--port", "70000"]).expect_usage();
    assert!(stderr.contains("within 0..=65535"), "{stderr}");
    let stderr = rhiz_run(&sandbox, &["search", "--query", "x", "--top-k", "abc"]).expect_usage();
    assert!(stderr.contains("must be an integer"), "{stderr}");
}

#[test]
fn a_runtime_refusal_is_exit_one_with_empty_stdout() {
    let sandbox = Sandbox::new("runtime");
    let missing = sandbox.path("nothing.sqlite3");
    let run = rhiz_run(
        &sandbox,
        &[
            "search",
            "--store",
            missing.to_str().expect("utf-8 path"),
            "--query",
            "anything",
        ],
    );
    let stderr = run.expect_error();
    assert!(stderr.contains("store not found"), "{stderr}");
    assert!(stderr.contains("does not exist") || stderr.contains("not found"));
}

#[test]
fn a_successful_command_emits_exactly_one_json_document() {
    let sandbox = Sandbox::new("one-doc");
    let store = sandbox.store_str();
    let run = rhiz_run(
        &sandbox,
        &[
            "remember",
            "--store",
            &store,
            "--content",
            "one json document please",
            "--type",
            "long_term",
            "--id",
            "mem-doc",
        ],
    );
    assert_eq!(run.code, 0, "stderr: {}", run.stderr);
    let value = run.json();
    assert_eq!(value["command"], "remember");
    assert_eq!(
        run.stdout.trim().lines().count(),
        1,
        "one document means one line: {:?}",
        run.stdout
    );
}

#[test]
fn credentials_are_never_printed_in_a_provider_report() {
    let sandbox = Sandbox::new("no-credential");
    let secret = "sk-proj-abcdefghijklmnopqrstuvwx";
    let run = run_env(
        &sandbox,
        &["doctor", "--no-probe"],
        &[
            (
                "RHIZOMA_EMBED_BASE_URL",
                "http://user:hunter2pass@example.com/v1",
            ),
            ("RHIZOMA_EMBED_API_KEY", secret),
            ("NAN_API_KEY", secret),
        ],
    );
    assert_eq!(run.code, 0, "stderr: {}", run.stderr);
    let value = run.json();
    assert_eq!(
        value["embed"]["base_url"], "http://***@example.com/v1",
        "the userinfo section is redacted before disclosure"
    );
    assert!(!run.stdout.contains("hunter2pass"), "{:?}", run.stdout);
    assert!(!run.stdout.contains(secret), "{:?}", run.stdout);
    assert!(!run.stderr.contains(secret), "{:?}", run.stderr);
}

#[test]
fn batch_error_isolation_masks_environment_credentials() {
    let sandbox = Sandbox::new("batch-redaction");
    let store = sandbox.store_str();
    let remember = rhiz_run(
        &sandbox,
        &[
            "remember",
            "--store",
            &store,
            "--content",
            "a record about wheels",
            "--type",
            "long_term",
            "--id",
            "mem-wheel",
        ],
    );
    assert_eq!(remember.code, 0);
    let secret = "sk-ant-abcdefghijklmnopqrstuvwx";
    let run = run_stdin_env(
        &sandbox,
        &["search", "--store", &store, "--batch"],
        &[("RHIZOMA_API_KEY", secret)],
        "{\"query\":\"wheels\"}\nnot json\n{\"query\":\"\"}\n",
    );
    assert_eq!(run.code, 0, "stderr: {}", run.stderr);
    assert!(!run.stdout.contains(secret));
    assert!(!run.stderr.contains(secret));
}
