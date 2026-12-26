//! Standalone host for the memory view and the telemetry view: opens a
//! window with the graph loaded from `--fixture <path>` (or a legacy
//! positional path argument), from the Studio live endpoint with `--url
//! <http://127.0.0.1:PORT/api/export/view>` (requires the crate's `live`
//! feature), or from the built-in seeded fixture
//! (`fixtures/sample-graph.json`) when none is given. With `--ledger
//! <path>` it mounts the telemetry view over the `rhizoma-usage-ledger/1`
//! JSONL ledger instead.
//!
//! Usage:
//!
//! ```text
//! memory-view-demo [--fixture <path>] [--url <http://127.0.0.1:PORT/api/export/view>]
//!                  [--ledger <path>]
//!                  [--layout <columns|radial|swimlanes>]
//!                  [--theme <observatory|cortex|graphite>]
//!                  [--state <populated|loading|nomatch|empty>] [--compact]
//!                  [legacy positional path]
//! ```
//!
//! The demo owns the window chrome only; the view owns header, rail,
//! canvas, inspector, timeline and status bar. Closing the last window
//! quits. States are data-driven: `--state` forces an initial display
//! state. `--url`, `--fixture` and `--ledger` are pairwise mutually
//! exclusive (a usage error, exit 2 — never a silent precedence). A
//! live-load failure (`--url`) prints the reason and exits — the demo
//! never silently falls back to the seed fixture; a non-loopback `--url`
//! host also draws a loud stderr warning that the transport is plain HTTP
//! (no TLS). `nomatch`/`empty` are also reachable in-app through the
//! search box and an empty fixture. `--layout`, `--state` and `--compact`
//! shape the memory view only; `--theme` colors both views.

use gpui_kit::*;
use rhizoma_view::{
    DisplayState, LayoutMode, MemoryGraphModel, MemoryView, Palette, TelemetryModel, TelemetryView,
};

const SEED_FIXTURE: &str = include_str!("../../fixtures/sample-graph.json");

fn usage() -> ! {
    eprintln!(
        "usage: memory-view-demo [--fixture <path>] [--url <http://127.0.0.1:PORT/api/export/view>]\n\
         \x20                        [--ledger <path>]\n\
         \x20                        [--layout <columns|radial|swimlanes>]\n\
         \x20                        [--theme <observatory|cortex|graphite>]\n\
         \x20                        [--state <populated|loading|nomatch|empty>] [--compact]\n\
         \x20                        [legacy positional path]"
    );
    std::process::exit(2);
}

struct Args {
    fixture: Option<String>,
    #[cfg(feature = "live")]
    url: Option<String>,
    ledger: Option<String>,
    layout: LayoutMode,
    palette: Palette,
    state: Option<DisplayState>,
    compact: bool,
}

fn parse_args() -> Args {
    let mut args = Args {
        fixture: None,
        #[cfg(feature = "live")]
        url: None,
        ledger: None,
        layout: LayoutMode::LayerColumns,
        palette: Palette::observatory(),
        state: None,
        compact: false,
    };
    let mut positional: Option<String> = None;
    let mut argv = std::env::args().skip(1);
    while let Some(arg) = argv.next() {
        match arg.as_str() {
            "--fixture" | "--layout" | "--theme" | "--state" | "--ledger" => {
                let value = argv.next().unwrap_or_else(|| {
                    eprintln!("error: {arg} needs a value");
                    std::process::exit(2);
                });
                match arg.as_str() {
                    "--fixture" => args.fixture = Some(value),
                    "--ledger" => args.ledger = Some(value),
                    "--layout" => {
                        args.layout = match value.as_str() {
                            "columns" => LayoutMode::LayerColumns,
                            "radial" => LayoutMode::RadialRings,
                            "swimlanes" => LayoutMode::SwimlaneTime,
                            other => {
                                eprintln!(
                                    "error: unknown layout {other} (columns|radial|swimlanes)"
                                );
                                std::process::exit(2);
                            }
                        };
                    }
                    "--theme" => {
                        args.palette = Palette::by_name(&value).unwrap_or_else(|| {
                            eprintln!("error: unknown theme {value} (observatory|cortex|graphite)");
                            std::process::exit(2);
                        });
                    }
                    _ => {
                        args.state = Some(match value.as_str() {
                            "populated" => DisplayState::Populated,
                            "loading" => DisplayState::Loading,
                            "nomatch" => DisplayState::NoMatch,
                            "empty" => DisplayState::Empty,
                            other => {
                                eprintln!(
                                    "error: unknown state {other} (populated|loading|nomatch|empty)"
                                );
                                std::process::exit(2);
                            }
                        });
                    }
                }
            }
            "--compact" => args.compact = true,
            #[cfg(feature = "live")]
            "--url" => {
                let value = argv.next().unwrap_or_else(|| {
                    eprintln!("error: --url needs a value");
                    std::process::exit(2);
                });
                args.url = Some(value);
            }
            #[cfg(not(feature = "live"))]
            "--url" => {
                eprintln!(
                    "error: --url requires the `live` feature; rebuild with `cargo build --features live`"
                );
                std::process::exit(2);
            }
            "--help" | "-h" => usage(),
            other if other.starts_with("--") => {
                eprintln!("error: unknown flag {other}");
                usage();
            }
            other => {
                if positional.is_none() {
                    positional = Some(other.to_string());
                }
            }
        }
    }
    if args.fixture.is_none() {
        args.fixture = positional;
    }
    args
}

fn load_from_fixture(fixture: Option<&str>) -> MemoryGraphModel {
    match fixture {
        Some(p) => MemoryGraphModel::from_json_path(p).unwrap_or_else(|e| {
            eprintln!("error reading {p}: {e}");
            std::process::exit(1);
        }),
        None => MemoryGraphModel::from_json_str(SEED_FIXTURE)
            .expect("the built-in seeded fixture validates"),
    }
}

fn main() {
    let args = parse_args();
    #[cfg(feature = "live")]
    let url = args.url.as_deref();
    #[cfg(not(feature = "live"))]
    let url = None;
    if let Err(e) = rhizoma_view::validate_source_flags_with_ledger(
        url,
        args.fixture.as_deref(),
        args.ledger.as_deref(),
    ) {
        eprintln!("error: {e}");
        std::process::exit(2);
    }

    // `--ledger` mounts the telemetry view over the usage ledger; the
    // memory view keeps the `--fixture`/`--url`/seed path below.
    if let Some(ledger_path) = args.ledger.as_deref() {
        let model = TelemetryModel::from_jsonl_path(ledger_path).unwrap_or_else(|e| {
            eprintln!("error reading {ledger_path}: {e}");
            std::process::exit(1);
        });
        let palette = args.palette;
        gpui_kit::application().run(move |cx| {
            gpui_kit::init(cx);
            cx.on_window_closed(|cx, _| {
                if cx.windows().is_empty() {
                    cx.quit();
                }
            })
            .detach();

            gpui_kit::open_window(
                WindowOptions {
                    window_bounds: Some(WindowBounds::centered(size(px(980.), px(640.)), cx)),
                    window_min_size: Some(size(px(560.), px(360.))),
                    titlebar: Some(TitlebarOptions {
                        title: Some("Rhizoma Telemetry — demo".into()),
                        ..Default::default()
                    }),
                    ..Default::default()
                },
                cx,
                move |_, cx| cx.new(|cx| TelemetryView::new(model, cx).with_palette(palette)),
            )
            .expect("failed to open the telemetry view window");
        });
        return;
    }

    #[cfg(feature = "live")]
    let model = match url {
        Some(url) => {
            // Plain HTTP only (no TLS dependency): a non-loopback host is
            // loud about it; loopback is the documented endpoint and stays
            // silent.
            if !rhizoma_view::is_loopback_url(url) {
                eprintln!(
                    "warning: {url} is not a loopback endpoint — the `live` loader speaks plain HTTP (no TLS); loopback (127.0.0.1/localhost) is the documented endpoint"
                );
            }
            rhizoma_view::fetch_view_document(url)
                .and_then(|doc| rhizoma_view::parse_view_document(&doc))
                .unwrap_or_else(|e| {
                    eprintln!("error loading {url}: {e}");
                    std::process::exit(1);
                })
        }
        None => load_from_fixture(args.fixture.as_deref()),
    };
    #[cfg(not(feature = "live"))]
    let model = load_from_fixture(args.fixture.as_deref());
    let palette = args.palette;
    let layout = args.layout;
    let state = args.state;
    let compact = args.compact;

    gpui_kit::application().run(move |cx| {
        gpui_kit::init(cx);
        cx.on_window_closed(|cx, _| {
            if cx.windows().is_empty() {
                cx.quit();
            }
        })
        .detach();

        gpui_kit::open_window(
            WindowOptions {
                window_bounds: Some(WindowBounds::centered(size(px(1180.), px(760.)), cx)),
                window_min_size: Some(size(px(720.), px(480.))),
                titlebar: Some(TitlebarOptions {
                    title: Some("Memory Brain — demo".into()),
                    ..Default::default()
                }),
                ..Default::default()
            },
            cx,
            move |_, cx| {
                cx.new(|cx| {
                    let mut view = MemoryView::new(model, cx)
                        .with_palette(palette)
                        .with_layout_mode(layout)
                        .with_compact(compact);
                    if let Some(state) = state {
                        view.set_state_override(Some(state));
                    }
                    view
                })
            },
        )
        .expect("failed to open the memory view window");
    });
}
