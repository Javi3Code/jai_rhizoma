//! The `rhizoma-mcp` binary: one long-lived stdio MCP server process.
//!
//! Configuration comes from the single resolver of `rhizoma-domain`
//! (`RHIZOMA_*` > legacy `JAI_CTX_*` > legacy `NAN_*` > workspace
//! `.rhizoma.json` > global settings chain > typed defaults), starting from
//! `RHIZOMA_WORKSPACE` when set, else the current directory.
//!
//! The canonical store is `localStorePath` / `RHIZOMA_LOCAL_STORE_PATH` when
//! configured, else `<home>/.rhizoma/rhizoma.sqlite3`. No network, no
//! listener: stdin to stdout, errors to stderr with exit code `1`.

#![forbid(unsafe_code)]

use std::io::{self, BufReader, BufWriter};
use std::path::PathBuf;
use std::process::ExitCode;

use rhizoma_domain::config::{DiskFs, Fs, ProcessEnv, resolve_settings};
use rhizoma_mcp::McpServer;
use rhizoma_server::ServerConfig;

fn main() -> ExitCode {
    match run() {
        Ok(()) => ExitCode::SUCCESS,
        Err(message) => {
            eprintln!("rhizoma-mcp: {message}");
            ExitCode::from(1)
        }
    }
}

fn run() -> Result<(), String> {
    let env = ProcessEnv;
    let fs = DiskFs;
    let workspace = std::env::var_os("RHIZOMA_WORKSPACE")
        .filter(|value| !value.is_empty())
        .map(PathBuf::from)
        .map_or_else(
            || std::env::current_dir().map_err(|error| format!("no working directory: {error}")),
            Ok,
        )?;
    let settings = resolve_settings(&env, &fs, &workspace)
        .map_err(|error| format!("invalid configuration: {error}"))?;
    let store_path = match &settings.local_store_path {
        Some(path) if !path.trim().is_empty() => PathBuf::from(path),
        _ => match fs.home_dir() {
            Some(home) => home.join(".rhizoma").join("rhizoma.sqlite3"),
            None => {
                return Err(
                    "no canonical store configured: set RHIZOMA_LOCAL_STORE_PATH (or \
localStorePath in the settings file)"
                        .to_string(),
                );
            }
        },
    };
    let server = McpServer::open(&ServerConfig::new(store_path), settings)
        .map_err(|error| error.to_string())?;
    let stdin = io::stdin();
    let stdout = io::stdout();
    let mut out = BufWriter::new(stdout.lock());
    server
        .serve(BufReader::new(stdin.lock()), &mut out)
        .map_err(|error| format!("stdio failed: {error}"))
}
