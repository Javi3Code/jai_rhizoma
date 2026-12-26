//! `jai-ctx` — audited legacy alias of the `rhiz` binary (pre-rename name).
//!
//! Thin wrapper: identical behaviour to the `rhiz` bin, which is a thin
//! wrapper over `rhizoma_cli::run`. The output contract (one JSON document on
//! stdout, exit 0/1/2, `rhiz: ...` on stderr) is documented on the library
//! crate.

#![forbid(unsafe_code)]

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    std::process::exit(rhizoma_cli::run(&args));
}
