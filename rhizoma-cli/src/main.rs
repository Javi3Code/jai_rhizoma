//! `rhiz` — the Rhizoma command line entry point (FASE 4, T3).
//!
//! The binary is the whole transport: [`parser`] turns `argv` into one
//! validated invocation (std only, deterministic) and [`verbs`] runs the verb
//! over the shipped crates. This module owns the output contract and nothing
//! else: one JSON document on stdout, exit code 0 on success, 1 on a runtime or
//! validation refusal (`rhiz: ...` on stderr, empty stdout) and 2 on a usage
//! refusal.

#![forbid(unsafe_code)]

mod parser;
mod verbs;

use std::io::Write;

use parser::{CliError, EXIT_ERROR, EXIT_OK, EXIT_USAGE, Parsed};
use verbs::Outcome;

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    std::process::exit(run(&args));
}

fn run(args: &[String]) -> i32 {
    match parser::parse(args) {
        Ok(Parsed::Help(text)) => {
            if write_stdout(&text) {
                EXIT_OK
            } else {
                EXIT_ERROR
            }
        }
        Ok(Parsed::Run(invocation)) => match verbs::execute(&invocation) {
            Ok(outcome) => emit(outcome),
            Err(error) => fail(&error),
        },
        Err(error) => fail(&error),
    }
}

fn emit(outcome: Outcome) -> i32 {
    match outcome {
        Outcome::Json(value) => {
            if write_stdout(&format!("{}\n", compact(&value))) {
                EXIT_OK
            } else {
                EXIT_ERROR
            }
        }
        Outcome::JsonFail(value) => {
            write_stdout(&format!("{}\n", compact(&value)));
            EXIT_ERROR
        }
        Outcome::JsonLines(values) => {
            let mut rendered = String::new();
            for value in values {
                rendered.push_str(&compact(&value));
                rendered.push('\n');
            }
            if write_stdout(&rendered) {
                EXIT_OK
            } else {
                EXIT_ERROR
            }
        }
        Outcome::Nothing => EXIT_OK,
    }
}

fn compact(value: &serde_json::Value) -> String {
    serde_json::to_string(value).unwrap_or_else(|_| "{}".to_string())
}

fn write_stdout(text: &str) -> bool {
    let mut stdout = std::io::stdout().lock();
    match stdout
        .write_all(text.as_bytes())
        .and_then(|()| stdout.flush())
    {
        Ok(()) => true,
        Err(error) => {
            let mut stderr = std::io::stderr().lock();
            let _ = writeln!(stderr, "rhiz: could not write stdout: {error}");
            false
        }
    }
}

fn fail(error: &CliError) -> i32 {
    let code = error.exit_code();
    let mut stderr = std::io::stderr().lock();
    let _ = writeln!(stderr, "rhiz: {}", error.message());
    if code == EXIT_USAGE {
        let _ = writeln!(
            stderr,
            "usage: rhiz COMMAND [OPTIONS]  (run `rhiz --help` for the verb list)"
        );
    }
    let _ = stderr.flush();
    code
}
