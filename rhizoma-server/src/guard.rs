//! Pure request guards: the loopback Host/Origin gate, the constant-time admin
//! token comparison and the closed write-route allowlist (audited
//! `_loopback_client`, `hmac.compare_digest`, `ADMIN_MUTATION_ROUTES`).

use crate::config::{
    ADMIN_MUTATION_ROUTES, API_WRITE_ROUTES, LOOPBACK_HOSTS, MULTI_AGENT_WRITE_ROUTES,
};

/// True when the request names a loopback client: the `Host` header must name
/// a loopback host and any `Origin` header must be an `http`/`https` loopback
/// origin (DNS-rebinding defence on every request).
pub fn loopback_client(host: Option<&str>, origin: Option<&str>) -> bool {
    let Some(host) = host else {
        return false;
    };
    if !host_header_is_loopback(host) {
        return false;
    }
    match origin {
        None => true,
        Some(origin) => origin_is_loopback(origin),
    }
}

/// Port of the audited `_loopback_client` Host parsing: `host`,
/// `host:port`, `[::1]` or `[::1]:port`, with a closed loopback host list.
pub fn host_header_is_loopback(value: &str) -> bool {
    let value = value.trim();
    if value.is_empty() {
        return false;
    }
    let head: String;
    if let Some(rest) = value.strip_prefix('[') {
        let Some(end) = rest.find(']') else {
            return false;
        };
        head = rest[..end].to_string();
        let after = &rest[end + 1..];
        if !after.is_empty() {
            let Some(port) = after.strip_prefix(':') else {
                return false;
            };
            if port.is_empty() || !port.bytes().all(|byte| byte.is_ascii_digit()) {
                return false;
            }
        }
    } else if let Some((before, port)) = value.rsplit_once(':') {
        if !port.is_empty() && !port.bytes().all(|byte| byte.is_ascii_digit()) {
            return false;
        }
        head = before.to_string();
    } else {
        head = value.to_string();
    }
    LOOPBACK_HOSTS.contains(&head.trim().to_ascii_lowercase().as_str())
}

/// True when `origin` is an `http`/`https` URL whose hostname is loopback.
pub fn origin_is_loopback(origin: &str) -> bool {
    let Some((scheme, rest)) = origin.split_once("://") else {
        return false;
    };
    if !scheme.eq_ignore_ascii_case("http") && !scheme.eq_ignore_ascii_case("https") {
        return false;
    }
    let authority = rest.split(['/', '?', '#']).next().unwrap_or_default();
    let host_port = authority
        .rsplit_once('@')
        .map(|(_, host)| host)
        .unwrap_or(authority);
    let hostname = if let Some(after) = host_port.strip_prefix('[') {
        match after.find(']') {
            Some(end) => &after[..end],
            None => return false,
        }
    } else {
        host_port.split(':').next().unwrap_or_default()
    };
    let hostname = hostname.trim();
    !hostname.is_empty() && LOOPBACK_HOSTS.contains(&hostname.to_ascii_lowercase().as_str())
}

/// Constant-time comparison of the presented token and the session token.
pub fn token_matches(provided: Option<&str>, expected: &str) -> bool {
    let Some(provided) = provided else {
        return false;
    };
    let left = provided.as_bytes();
    let right = expected.as_bytes();
    if left.len() != right.len() {
        return false;
    }
    let mut difference = 0_u8;
    for (a, b) in left.iter().zip(right.iter()) {
        difference |= a ^ b;
    }
    difference == 0
}

/// Whether `path` is one of the two allowlisted Gaia admin mutations.
pub fn is_admin_mutation_route(path: &str) -> bool {
    ADMIN_MUTATION_ROUTES.contains(&path)
}

/// Whether `path` is one of the REST API write routes served by the opt-in
/// admin session.
pub fn is_api_write_route(path: &str) -> bool {
    API_WRITE_ROUTES.contains(&path)
}

/// Whether `path` is one of the multi-agent write routes served by the opt-in
/// admin session (FASE 7 T3).
pub fn is_multi_agent_write_route(path: &str) -> bool {
    MULTI_AGENT_WRITE_ROUTES.contains(&path)
}

/// Whether `path` is allowed as a POST target in admin mode.
pub fn is_admin_write_route(path: &str) -> bool {
    is_admin_mutation_route(path) || is_api_write_route(path) || is_multi_agent_write_route(path)
}

/// Every allowlisted admin write route, in disclosure order.
pub fn admin_write_routes() -> Vec<&'static str> {
    ADMIN_MUTATION_ROUTES
        .iter()
        .chain(API_WRITE_ROUTES.iter())
        .chain(MULTI_AGENT_WRITE_ROUTES.iter())
        .copied()
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn host_and_origin_parsing_matches_the_audited_rules() {
        assert!(loopback_client(Some("127.0.0.1:8765"), None));
        assert!(loopback_client(Some("localhost"), None));
        assert!(loopback_client(
            Some("[::1]:9"),
            Some("http://localhost:8765")
        ));
        assert!(!loopback_client(None, None));
        assert!(!loopback_client(Some("evil.example.com"), None));
        assert!(!loopback_client(Some("127.0.0.1"), Some("ftp://127.0.0.1")));
        assert!(!loopback_client(
            Some("127.0.0.1"),
            Some("http://evil.example.com")
        ));
        assert!(!host_header_is_loopback("[::1"));
        assert!(!host_header_is_loopback("localhost:port"));
    }

    #[test]
    fn token_comparison_is_exact() {
        assert!(token_matches(Some("abc"), "abc"));
        assert!(!token_matches(Some("abd"), "abc"));
        assert!(!token_matches(Some("abcd"), "abc"));
        assert!(!token_matches(None, "abc"));
        assert!(!token_matches(Some(""), "abc"));
    }

    #[test]
    fn allowlists_are_closed() {
        assert!(is_admin_mutation_route("/api/admin/gaia/apply"));
        assert!(is_admin_mutation_route("/api/admin/gaia/restore"));
        assert!(!is_admin_mutation_route("/api/episodes"));
        assert!(is_api_write_route("/api/records"));
        assert!(is_api_write_route("/api/context"));
        assert!(!is_api_write_route("/api/stats"));
        assert!(is_multi_agent_write_route("/api/agents"));
        assert!(is_admin_write_route("/api/shares"));
        assert!(!is_admin_write_route("/api/nope"));
    }
}
