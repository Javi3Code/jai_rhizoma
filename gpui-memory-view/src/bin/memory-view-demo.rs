//! Standalone host for the memory view: opens a window with the graph
//! loaded from `--fixture <path>` (or a legacy positional path argument),
//! or from the built-in seeded fixture (`fixtures/sample-graph.json`)
//! when none is given.
//!
//! Usage:
//!
//! ```text
//! memory-view-demo [--fixture <path>] [--layout <columns|radial|swimlanes>]
//!                  [--theme <observatory|cortex|graphite>]
//!                  [--state <populated|loading|nomatch|empty>] [--compact]
//!                  [legacy positional path]
//! ```
//!
//! The demo owns the window chrome only; the view owns header, rail,
//! canvas, inspector, timeline and status bar. Closing the last window
//! quits. States are data-driven: `--state` forces an initial display
//! state (the demo has no live loader), `nomatch`/`empty` are also
//! reachable in-app through the search box and an empty fixture.

use gpui_kit::*;
use jai_memory_view::{DisplayState, LayoutMode, MemoryGraphModel, MemoryView, Palette};

const SEED_FIXTURE: &str = include_str!("../../fixtures/sample-graph.json");

fn usage() -> ! {
    eprintln!(
        "usage: memory-view-demo [--fixture <path>] [--layout <columns|radial|swimlanes>]\n\
         \x20                        [--theme <observatory|cortex|graphite>]\n\
         \x20                        [--state <populated|loading|nomatch|empty>] [--compact]\n\
         \x20                        [legacy positional path]"
    );
    std::process::exit(2);
}

struct Args {
    fixture: Option<String>,
    layout: LayoutMode,
    palette: Palette,
    state: Option<DisplayState>,
    compact: bool,
}

fn parse_args() -> Args {
    let mut args = Args {
        fixture: None,
        layout: LayoutMode::LayerColumns,
        palette: Palette::observatory(),
        state: None,
        compact: false,
    };
    let mut positional: Option<String> = None;
    let mut argv = std::env::args().skip(1);
    while let Some(arg) = argv.next() {
        match arg.as_str() {
            "--fixture" | "--layout" | "--theme" | "--state" => {
                let value = argv.next().unwrap_or_else(|| {
                    eprintln!("error: {arg} needs a value");
                    std::process::exit(2);
                });
                match arg.as_str() {
                    "--fixture" => args.fixture = Some(value),
                    "--layout" => {
                        args.layout = match value.as_str() {
                            "columns" => LayoutMode::LayerColumns,
                            "radial" => LayoutMode::RadialRings,
                            "swimlanes" => LayoutMode::SwimlaneTime,
                            other => {
                                eprintln!("error: unknown layout {other} (columns|radial|swimlanes)");
                                std::process::exit(2);
                            }
                        };
                    }
                    "--theme" => {
                        args.palette = Palette::by_name(&value).unwrap_or_else(|| {
                            eprintln!(
                                "error: unknown theme {value} (observatory|cortex|graphite)"
                            );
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

fn main() {
    let args = parse_args();
    let model = match args.fixture.as_deref() {
        Some(p) => MemoryGraphModel::from_json_path(p).unwrap_or_else(|e| {
            eprintln!("error reading {p}: {e}");
            std::process::exit(1);
        }),
        None => MemoryGraphModel::from_json_str(SEED_FIXTURE)
            .expect("the built-in seeded fixture validates"),
    };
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
                window_bounds: Some(WindowBounds::centered(
                    size(px(1180.), px(760.)),
                    cx,
                )),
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