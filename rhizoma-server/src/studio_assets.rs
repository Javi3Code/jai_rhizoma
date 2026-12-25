//! The compiled-in Studio asset bundle (FASE 4, T4): the audited Python
//! Studio page migrated to an offline HTML/CSS/JS bundle served by the
//! loopback server.
//!
//! Every asset is embedded at compile time with `include_str!`, so serving it
//! never touches the filesystem and the served bytes are byte-identical on
//! every call (deterministic render). The bundle makes no external request:
//! no remote font, no CDN, no XML namespace URL, no protocol-relative URL —
//! only the two local asset paths and the local read-only API routes.

/// The exact Content-Type of the HTML page.
pub const CONTENT_TYPE_HTML: &str = "text/html; charset=utf-8";
/// The exact Content-Type of the JavaScript asset.
pub const CONTENT_TYPE_JAVASCRIPT: &str = "text/javascript; charset=utf-8";
/// The exact Content-Type of the stylesheet asset.
pub const CONTENT_TYPE_CSS: &str = "text/css; charset=utf-8";

/// The served path of the Studio page.
pub const INDEX_PATH: &str = "/";
/// The served path of the Studio script.
pub const APP_JS_PATH: &str = "/studio/app.js";
/// The served path of the Studio stylesheet.
pub const STYLES_CSS_PATH: &str = "/studio/styles.css";

/// Number of assets the bundle ships.
pub const ASSET_COUNT: usize = 3;

const INDEX_HTML: &str = include_str!("../studio/index.html");
const APP_JS: &str = include_str!("../studio/app.js");
const STYLES_CSS: &str = include_str!("../studio/styles.css");

/// One compiled-in Studio asset: its served path, its exact Content-Type and
/// its embedded bytes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Asset {
    /// The served route path.
    pub path: &'static str,
    /// The exact Content-Type header value.
    pub content_type: &'static str,
    /// The embedded asset body.
    pub body: &'static str,
}

/// The compiled-in Studio page.
pub fn index_html() -> &'static str {
    INDEX_HTML
}

/// The compiled-in Studio script.
pub fn app_js() -> &'static str {
    APP_JS
}

/// The compiled-in Studio stylesheet.
pub fn styles_css() -> &'static str {
    STYLES_CSS
}

/// The whole bundle, in canonical order: page, script, stylesheet.
pub fn assets() -> [Asset; ASSET_COUNT] {
    [
        Asset {
            path: INDEX_PATH,
            content_type: CONTENT_TYPE_HTML,
            body: INDEX_HTML,
        },
        Asset {
            path: APP_JS_PATH,
            content_type: CONTENT_TYPE_JAVASCRIPT,
            body: APP_JS,
        },
        Asset {
            path: STYLES_CSS_PATH,
            content_type: CONTENT_TYPE_CSS,
            body: STYLES_CSS,
        },
    ]
}

/// The asset the bundle owns for `path`, for an exact match only: an unknown
/// or traversal path is never resolved against the filesystem.
pub fn asset(path: &str) -> Option<Asset> {
    assets().into_iter().find(|asset| asset.path == path)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bundle_table_is_exact_and_never_empty() {
        let assets = assets();
        assert_eq!(assets.len(), ASSET_COUNT);
        for asset in assets {
            assert!(!asset.body.is_empty(), "{} is embedded", asset.path);
        }
        assert_eq!(asset("/").map(|a| a.content_type), Some(CONTENT_TYPE_HTML));
        assert_eq!(
            asset("/studio/app.js").map(|a| a.content_type),
            Some(CONTENT_TYPE_JAVASCRIPT)
        );
        assert_eq!(
            asset("/studio/styles.css").map(|a| a.content_type),
            Some(CONTENT_TYPE_CSS)
        );
        assert!(asset("/studio/../studio/app.js").is_none());
        assert!(asset("/studio/other.js").is_none());
    }
}
