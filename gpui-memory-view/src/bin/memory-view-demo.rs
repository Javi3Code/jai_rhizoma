//! Standalone host for the memory view: opens a window with the graph
//! loaded from a JSON path argument, or from the built-in seeded fixture
//! (`fixtures/sample-graph.json`) when no argument is given.
//!
//! Usage: `memory-view-demo [path/to/graph.json]`
//!
//! The demo owns the window chrome only; the view owns header, canvas,
//! legend and status bar. Closing the last window quits.

use gpui_kit::*;
use jai_memory_view::{MemoryGraphModel, MemoryView, Palette};

const SEED_FIXTURE: &str = include_str!("../../fixtures/sample-graph.json");

fn main() {
    let path = std::env::args().nth(1);
    let model = match path.as_deref() {
        Some(p) => MemoryGraphModel::from_json_path(p).unwrap_or_else(|e| {
            eprintln!("error reading {p}: {e}");
            std::process::exit(1);
        }),
        None => MemoryGraphModel::from_json_str(SEED_FIXTURE)
            .expect("the built-in seeded fixture validates"),
    };

    gpui_kit::application().run(|cx| {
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
            |_, cx| {
                cx.new(|cx| {
                    MemoryView::new(model, cx).with_palette(Palette::observatory())
                })
            },
        )
        .expect("failed to open the memory view window");
    });
}