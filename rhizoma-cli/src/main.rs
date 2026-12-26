//! `rhiz` — the Rhizoma command line entry point (FASE 4, T3).
//!
//! Thin wrapper: the transport lives in the library (`rhizoma_cli::run`);
//! this bin only reads `argv` and exits with the library's status code. The
//! output contract (one JSON document on stdout, exit 0/1/2, `rhiz: ...` on
//! stderr) is documented on the library crate.

#![forbid(unsafe_code)]

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    std::process::exit(rhizoma_cli::run(&args));
}
