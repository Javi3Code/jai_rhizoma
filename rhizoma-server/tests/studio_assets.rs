//! The Studio asset bundle tests (FASE 4, T4): the compiled-in HTML/JS/CSS
//! bundle is served with exact Content-Types, makes no external requests,
//! references only API paths that exist in the server route table, renders
//! deterministically without RNG, keeps the admin actions behind the two-step
//! token flow and reports Gaia unavailability honestly.

mod common;

use common::Harness;
use rhizoma_server::config::{ADMIN_TOKEN_HEADER, GAIA_UNAVAILABLE_ADMIN_ERROR};
use rhizoma_server::studio_assets;

/// The 20 audited `GET /api/*` route templates of the Python Studio
/// (`docs/migration/AUDIT.md` §4) plus the HTML route.
const AUDITED_GET_ROUTES: [&str; 20] = [
    "/api/graph",
    "/api/episodes",
    "/api/episodes/",
    "/api/timeline",
    "/api/contradictions",
    "/api/provenance/",
    "/api/context",
    "/api/backups",
    "/api/stats",
    "/api/agent-network",
    "/api/system",
    "/api/gaia/status",
    "/api/gaia/review",
    "/api/gaia/quarantine",
    "/api/gaia/trace",
    "/api/gaia/decisions",
    "/api/gaia/comparison",
    "/api/admin/gaia/preview",
    "/api/retrieval-explain",
    "/api/export/view",
];

/// The two allowlisted `POST /api/admin/gaia/*` mutations.
const AUDITED_POST_ROUTES: [&str; 2] = ["/api/admin/gaia/apply", "/api/admin/gaia/restore"];

/// The whole served bundle: the HTML page plus the JS and CSS assets.
fn bundle_text() -> String {
    let mut text = String::new();
    text.push_str(studio_assets::index_html());
    text.push_str(studio_assets::app_js());
    text.push_str(studio_assets::styles_css());
    text
}

/// Extracts every `/api/...` literal from the bundle text (the closed set of
/// API paths the frontend can ever request).
fn referenced_api_paths(bundle: &str) -> Vec<String> {
    let mut found: Vec<String> = Vec::new();
    let bytes = bundle.as_bytes();
    let needle = "/api/";
    let mut cursor = 0_usize;
    while let Some(offset) = bundle[cursor..].find(needle) {
        let start = cursor + offset;
        let mut end = start + needle.len();
        while end < bytes.len() {
            let ch = bytes[end] as char;
            if ch.is_ascii_alphanumeric() || ch == '/' || ch == '-' || ch == '_' {
                end += 1;
            } else {
                break;
            }
        }
        let token = &bundle[start..end];
        if !found.iter().any(|path| path == token) {
            found.push(token.to_string());
        }
        cursor = end;
    }
    found.sort();
    found
}

/// The concrete request target used to probe one referenced API template.
fn probe_target(token: &str) -> String {
    if token.ends_with('/') {
        return format!("{token}studio-probe");
    }
    match token {
        "/api/search" | "/api/context" | "/api/retrieval-explain" => format!("{token}?query=probe"),
        "/api/gaia/comparison" => format!("{token}?key=studio-probe"),
        "/api/admin/gaia/preview" => format!("{token}?op=cure"),
        _ => token.to_string(),
    }
}

/// The body of a named JS function, from its declaration to the first closing
/// brace at column zero.
fn function_body(source: &str, name: &str) -> String {
    let marker = format!("function {name}(");
    let start = source
        .find(&marker)
        .unwrap_or_else(|| panic!("function `{name}` is missing from the bundle"));
    let rest = &source[start..];
    let end = rest
        .find("\n}\n")
        .unwrap_or_else(|| panic!("function `{name}` is unterminated"));
    rest[..end].to_string()
}

#[test]
fn bundle_is_served_with_exact_content_types() {
    let harness = Harness::read_only();

    let index = harness.get("/");
    assert_eq!(index.status, 200);
    assert_eq!(
        index.header("content-type"),
        Some("text/html; charset=utf-8"),
        "the page is served as HTML"
    );
    assert!(index.body.to_ascii_lowercase().contains("<!doctype html"));
    assert!(
        index.body.contains("/studio/app.js"),
        "the page loads the local script"
    );
    assert!(
        index.body.contains("/studio/styles.css"),
        "the page loads the local stylesheet"
    );

    let script = harness.get("/studio/app.js");
    assert_eq!(script.status, 200);
    assert_eq!(
        script.header("content-type"),
        Some("text/javascript; charset=utf-8"),
        "the script is served as JavaScript"
    );
    assert!(script.body.len() > 1_000, "the script is the real frontend");

    let styles = harness.get("/studio/styles.css");
    assert_eq!(styles.status, 200);
    assert_eq!(
        styles.header("content-type"),
        Some("text/css; charset=utf-8"),
        "the stylesheet is served as CSS"
    );
    assert!(styles.body.contains('{'), "the stylesheet is real CSS");

    let missing = harness.get("/studio/absent.js");
    assert_eq!(missing.status, 404);
    assert_eq!(missing.error(), "no route: /studio/absent.js");

    // Path traversal never reaches the compiled-in table.
    let traversal = harness.get("/studio/../studio/app.js");
    assert_eq!(traversal.status, 404);

    // The asset table itself answers with the exact same types.
    let index_asset = studio_assets::asset("/").expect("the page is an asset");
    assert_eq!(index_asset.content_type, "text/html; charset=utf-8");
    let script_asset = studio_assets::asset("/studio/app.js").expect("the script is an asset");
    assert_eq!(script_asset.content_type, "text/javascript; charset=utf-8");
    let style_asset = studio_assets::asset("/studio/styles.css").expect("the css is an asset");
    assert_eq!(style_asset.content_type, "text/css; charset=utf-8");
    assert!(studio_assets::asset("/studio/other.js").is_none());

    // The served bytes are the compiled-in bytes, read from no filesystem.
    assert_eq!(index.body, studio_assets::index_html());
    assert_eq!(script.body, studio_assets::app_js());
    assert_eq!(styles.body, studio_assets::styles_css());
}

#[test]
fn bundle_makes_no_external_requests() {
    for (name, body) in [
        ("/", studio_assets::index_html()),
        ("/studio/app.js", studio_assets::app_js()),
        ("/studio/styles.css", studio_assets::styles_css()),
    ] {
        assert!(!body.contains("http://"), "{name} carries no http:// URL");
        assert!(!body.contains("https://"), "{name} carries no https:// URL");
        assert!(
            !body.contains("//cdn"),
            "{name} carries no protocol-relative CDN"
        );
        assert!(!body.contains("//fonts"), "{name} carries no remote font");
        assert!(
            !body.contains("@import"),
            "{name} imports no remote stylesheet"
        );
        assert!(
            !body.contains("xmlns="),
            "{name} carries no XML namespace URL"
        );
        assert!(
            !body.contains("src=\"//"),
            "{name} loads no protocol-relative script"
        );
    }
    // The only script and stylesheet the page loads are the local assets.
    let index = studio_assets::index_html();
    assert!(index.contains("<script src=\"/studio/app.js\"></script>"));
    assert!(index.contains("<link rel=\"stylesheet\" href=\"/studio/styles.css\">"));
}

#[test]
fn audited_endpoints_are_referenced_by_the_frontend() {
    let bundle = bundle_text();
    for path in AUDITED_GET_ROUTES {
        assert!(
            bundle.contains(path),
            "the frontend references the audited route {path}"
        );
    }
    for path in AUDITED_POST_ROUTES {
        assert!(
            bundle.contains(path),
            "the frontend references the audited admin mutation {path}"
        );
    }
    for path in ["/api/config", "/api/search"] {
        assert!(
            bundle.contains(path),
            "the frontend references the REST read {path}"
        );
    }
}

#[test]
fn every_frontend_api_path_exists_in_the_route_table() {
    let bundle = bundle_text();
    let referenced = referenced_api_paths(&bundle);
    assert!(
        referenced.len() >= 20,
        "the bundle references the audited API surface, found {referenced:?}"
    );
    let harness = Harness::admin();
    for token in &referenced {
        if AUDITED_POST_ROUTES.contains(&token.as_str()) {
            let body = if token.ends_with("apply") {
                "{\"op\":\"cure\"}"
            } else {
                "{\"keys\":[\"studio-probe\"]}"
            };
            let response = harness.admin_post(token, body);
            assert_eq!(
                response.status, 503,
                "{token} is allowlisted and reaches the route"
            );
            assert_eq!(response.error(), GAIA_UNAVAILABLE_ADMIN_ERROR);
            continue;
        }
        let target = probe_target(token);
        let response = harness.get(&target);
        if response.status == 404 {
            let error = response.error();
            assert!(
                !error.starts_with("no route:"),
                "the frontend references {token} but the route table has no such route: {error}"
            );
        }
        assert!(
            matches!(response.status, 200 | 400 | 404),
            "{token} answered {}",
            response.status
        );
    }
    // The probe set covers the closed audited list: nothing audited is missing.
    for path in AUDITED_GET_ROUTES {
        assert!(
            referenced.iter().any(|token| token == path),
            "the audited route {path} is referenced by the frontend"
        );
    }
}

#[test]
fn render_is_deterministic_and_rng_free() {
    // The bundle is compiled in: the same bytes on every call and every serve.
    assert_eq!(studio_assets::index_html(), studio_assets::index_html());
    assert_eq!(studio_assets::app_js(), studio_assets::app_js());
    assert_eq!(studio_assets::styles_css(), studio_assets::styles_css());

    let harness = Harness::read_only();
    let first = harness.get("/studio/app.js").body;
    let second = harness.get("/studio/app.js").body;
    assert_eq!(first, second, "the served script is byte-identical");

    let js = studio_assets::app_js();
    assert!(!js.contains("Math.random"), "no RNG in the bundle");
    assert!(!js.contains("getRandomValues"), "no CSPRNG in the bundle");
    assert!(
        !js.contains("performance.now"),
        "no wall-clock input in the layout"
    );

    // The graph layout is the closed-form RadialRings port: constant tables,
    // sorted ids, no randomness and no clock.
    let layout = function_body(js, "graphLayout");
    assert!(layout.contains("GRAPH_RING_RADIUS"));
    assert!(layout.contains("Math.cos(angle)"));
    assert!(layout.contains("Math.sin(angle)"));
    assert!(layout.contains("-90 + ring * 17"));
    assert!(!layout.contains("random"));
    assert!(!layout.contains("Date"));
    assert!(
        js.contains("const GRAPH_CENTER = [412, 352];"),
        "the audited design-space centre is pinned"
    );
    assert!(
        js.contains("const GRAPH_RING_RADIUS = [58, 100, 148, 196, 240, 282];"),
        "the audited ring radii are pinned"
    );
    let control = function_body(js, "graphEdgeControl");
    assert!(
        control.contains("0.36"),
        "the radial edge control pulls 36% toward the centre"
    );

    // The month strip is constant-driven as well.
    let buckets = function_body(js, "monthBuckets");
    assert!(buckets.contains("i < 12"));
    assert!(!buckets.contains("Date"));
    assert!(js.contains(
        "const MONTH_NAMES = [\"ene\", \"feb\", \"mar\", \"abr\", \"may\", \"jun\", \"jul\", \"ago\", \"sep\", \"oct\", \"nov\", \"dic\"];"
    ));
}

#[test]
fn admin_two_step_actions_are_present_and_token_gated() {
    let html = studio_assets::index_html();
    let js = studio_assets::app_js();

    // The disclosures the audited page carries.
    assert!(html.contains("read-only local view over stored memory"));
    assert!(html.to_lowercase().contains("loopback only"));
    assert!(html.to_lowercase().contains("offline"));

    // The token is typed at runtime: a password input, never baked into the
    // source and never persisted by the page.
    assert!(js.contains("id=\"admin-token\""));
    assert!(js.contains("type=\"password\""));
    assert!(
        js.contains("X-Rhizoma-Admin-Token"),
        "the token header name is disclosed in the form"
    );
    assert!(!js.contains("localStorage"), "the token is never persisted");
    assert!(
        !js.contains("sessionStorage"),
        "the token is never persisted"
    );
    assert!(
        !js.contains("document.cookie"),
        "the token is never persisted"
    );

    // Two-step UX: a read-only preview renders the plan and only then reveals
    // the confirm button, which sends the admin POST with the token.
    assert!(js.contains("id=\"admin-preview\""));
    assert!(js.contains("id=\"admin-apply\" style=\"display:none\""));
    assert!(js.contains("confirm apply"));
    assert!(js.contains("/api/admin/gaia/preview?op="));
    assert!(js.contains("apply.style.display = \"\""));
    assert!(js.contains("apply.style.display = \"none\""));
    assert!(js.contains("apiPost(\"/api/admin/gaia/apply\""));
    assert!(js.contains("apiPost(\"/api/admin/gaia/restore\""));

    // 403/405 answers from the server are surfaced, not swallowed.
    assert!(js.contains("status === 403"));
    assert!(js.contains("status === 405"));
    assert!(js.contains("403 forbidden"));
    assert!(js.contains("405 read-only"));

    // The read-only default is disclosed when admin mode is off.
    assert!(js.contains("admin mode is off"));
    assert!(js.contains("report.admin.enabled"));
}

#[test]
fn gaia_views_report_unavailability_honestly() {
    let js = studio_assets::app_js();
    for route in [
        "/api/gaia/status",
        "/api/gaia/review",
        "/api/gaia/quarantine",
        "/api/gaia/decisions",
        "/api/gaia/comparison",
    ] {
        assert!(js.contains(route), "the gaia view reads {route}");
    }
    // FASE 4 has no caretaker: every gaia readout checks `available === false`
    // and renders the server's own reason instead of inventing data.
    assert!(js.contains("status.available === false"));
    assert!(js.contains("review.available === false"));
    assert!(js.contains("quarantine.available === false"));
    assert!(js.contains("decisions.available === false"));
    assert!(js.contains("plan.available === false"));
    assert!(js.contains("unavailable: "));
    assert!(
        !js.contains("\"available\": true"),
        "the frontend never fabricates an available gaia payload"
    );
}

#[test]
fn export_view_download_link_is_present() {
    let html = studio_assets::index_html();
    assert!(
        html.contains("href=\"/api/export/view\""),
        "the export is a real download link to the read-only route"
    );
    assert!(html.contains("download=\"rhizoma-view-1.json\""));
    assert!(html.contains("id=\"export-view\""));
}

#[test]
fn hash_deep_linking_and_structured_detail_are_present() {
    let html = studio_assets::index_html();
    let js = studio_assets::app_js();

    assert!(js.contains("hashchange"));
    assert!(js.contains("location.hash"));
    assert!(js.contains("\"#/episodes/\""));
    assert!(js.contains("\"#/provenance/\""));
    assert!(js.contains("\"#/why-retrieved/\""));
    assert!(js.contains("function detailPanel"));
    assert!(js.contains("id=\"detail-raw-toggle\""));
    assert!(js.contains("provenance ledger"));
    assert!(js.contains("why retrieved"));

    // Every screen the task names has a navigation entry.
    for view in [
        "dashboard",
        "episodes",
        "graph",
        "timeline",
        "search",
        "why-retrieved",
        "provenance",
        "contradictions",
        "config",
        "stats",
        "system",
        "gaia",
        "backups",
        "agent-network",
        "context",
    ] {
        assert!(
            html.contains(&format!("data-view=\"{view}\"")),
            "the navigation exposes the `{view}` view"
        );
    }
}

#[test]
fn episodes_and_search_views_use_the_real_payload_fields() {
    let js = studio_assets::app_js();
    // The canonical episode summary carries no title and no content: the
    // explorer renders the real fields and links the detail route.
    assert!(js.contains("/api/episodes?"));
    assert!(js.contains("kind"));
    assert!(js.contains("status"));
    assert!(js.contains("owner"));
    assert!(js.contains("created_at"));
    // Search results are the frozen hit fields, with the hybrid score as the
    // ordering key.
    assert!(js.contains("hybrid_score"));
    assert!(js.contains("results"));
    // The retrieval explanation keeps the keyword-only disclosure visible.
    assert!(js.contains("report.disclosure"));
    assert!(js.contains("report.vector_disclosure"));
    // Configuration and observability read their own routes.
    assert!(js.contains("/api/config"));
    assert!(js.contains("credentials"));
    assert!(js.contains("/api/system"));
    assert!(js.contains("observability"));
}

#[test]
fn admin_token_header_name_is_the_audited_one() {
    assert_eq!(ADMIN_TOKEN_HEADER, "X-Rhizoma-Admin-Token");
    let js = studio_assets::app_js();
    assert!(js.contains("\"X-Rhizoma-Admin-Token\""));
}
#[test]
fn served_bundle_is_byte_identical_across_requests_and_harnesses() {
    let first = Harness::read_only();
    let second = Harness::read_only();
    for (path, expected) in [
        ("/", studio_assets::index_html()),
        ("/studio/app.js", studio_assets::app_js()),
        ("/studio/styles.css", studio_assets::styles_css()),
    ] {
        let one = first.get(path);
        let again = first.get(path);
        let other = second.get(path);
        assert_eq!(one.status, 200, "{path}");
        assert_eq!(one.body, expected, "{path} serves the compiled-in bytes");
        assert_eq!(one.body, again.body, "{path} is byte-identical on repeat");
        assert_eq!(
            one.body, other.body,
            "{path} is byte-identical across harnesses"
        );
    }
}

#[test]
fn bundle_size_is_reported_and_every_view_has_a_render_function() {
    let assets = studio_assets::assets();
    assert_eq!(assets.len(), studio_assets::ASSET_COUNT);
    let total: usize = assets.iter().map(|asset| asset.body.len()).sum();
    assert!(
        total > 10_000,
        "the shipped bundle carries the real page ({total} bytes)"
    );
    assert!(
        total < 512 * 1024,
        "the shipped bundle stays lightweight ({total} bytes)"
    );

    let html = studio_assets::index_html();
    let js = studio_assets::app_js();
    let mut views: Vec<String> = Vec::new();
    let mut cursor = 0_usize;
    while let Some(offset) = html[cursor..].find("data-view=\"") {
        let start = cursor + offset + "data-view=\"".len();
        let end = start + html[start..].find('"').expect("closed data-view attribute");
        let view = html[start..end].to_string();
        if !views.contains(&view) {
            views.push(view);
        }
        cursor = end;
    }
    assert_eq!(
        views.len(),
        15,
        "the navigation publishes exactly fifteen views: {views:?}"
    );
    for view in &views {
        let marker = if view.contains('-') {
            format!("async \"{view}\"()")
        } else {
            format!("async {view}()")
        };
        assert!(
            js.contains(&marker),
            "the bundle renders the {view} view with {marker}"
        );
    }
}

#[test]
fn new_observability_routes_are_referenced_in_the_bundle() {
    let html = studio_assets::index_html();
    let js = studio_assets::app_js();
    assert!(
        js.contains("/api/metrics"),
        "the bundle reads the metrics export"
    );
    assert!(
        js.contains("/api/doctor"),
        "the bundle reads the doctor diagnostics"
    );
    assert!(
        html.contains("href=\"/api/metrics\""),
        "noscript exposes /api/metrics"
    );
    assert!(
        html.contains("href=\"/api/doctor\""),
        "noscript exposes /api/doctor"
    );
    assert!(
        js.contains("report.retrieval_trace"),
        "why-retrieved reads the trace artifact"
    );
    assert!(
        js.contains("trace.stages"),
        "why-retrieved renders the per-stage trace"
    );

    let harness = Harness::read_only();
    for path in ["/api/metrics", "/api/doctor"] {
        let response = harness.get(path);
        assert_eq!(response.status, 200, "the frontend route {path} exists");
        assert!(response.json().is_object());
    }
}

#[test]
fn why_retrieved_panel_renders_the_redacted_trace_artifact() {
    let js = studio_assets::app_js();
    assert!(js.contains("report.retrieval_trace"));
    assert!(js.contains("trace.schema"));
    assert!(js.contains("trace.query_digest"));
    assert!(js.contains("trace.stages"));
    assert!(js.contains("stage.latency_ms"));
    assert!(js.contains("stage.count"));
    assert!(js.contains("report.plan_trace"));
    assert!(js.contains("report.disclosure"));
    assert!(js.contains("item.evidence"));
    // The trace panel never claims to show raw record content.
    assert!(js.contains("ids, scores, latency and digests only"));
}

#[test]
fn system_view_renders_metrics_and_doctor_diagnostics() {
    let js = studio_assets::app_js();
    assert!(js.contains("api(\"/api/metrics\")"));
    assert!(js.contains("api(\"/api/doctor\")"));
    assert!(js.contains("observability diagnostics"));
    assert!(js.contains("doctor checks"));
    assert!(js.contains("metrics export"));
    assert!(js.contains("report.observability"));
    assert!(js.contains("local_only"));
    assert!(js.contains("export_enabled"));
    assert!(js.contains("by-construction"));
}
