//! Fixed own-scenario sync measurement (FASE 7 T2).
//!
//! Run with `cargo run -p rhizoma-sync --example sync_measure --release`.
//! Numbers are synthetic, single-run, two-replica, in-process figures and must
//! be quoted with those caveats (see `rhizoma_sync::measure`).

use rhizoma_sync::measure::{Workload, format_report, run_workload};

fn main() {
    let workloads = [
        (
            "n=1000",
            Workload {
                n_records: 1_000,
                reps: 20,
            },
        ),
        (
            "n=10000",
            Workload {
                n_records: 10_000,
                reps: 5,
            },
        ),
    ];
    for (label, workload) in workloads {
        match run_workload(&workload) {
            Ok(report) => println!("{}", format_report(label, &report)),
            Err(error) => {
                eprintln!("[{label}] measurement failed: {error}");
                std::process::exit(1);
            }
        }
    }
}
