//! The loopback HTTP provider: OpenAI-compatible `/v1/embeddings` and
//! `/v1/rerank` against a loopback mock server, keyless on loopback, strict
//! response validation, explicit timeouts and degradation reporting.

mod common;

use std::time::{Duration, Instant};

use common::{MockServer, Reply};
use rhizoma_ai::{
    CapabilityKind, EmbedRequest, EmbedRole, Embedder, LoopbackProvider, ProviderConfig,
    ProviderError, RerankRequest, Reranker,
};
use rhizoma_domain::DegradedReason;

fn provider_for(base_url: String, mutate: impl FnOnce(&mut ProviderConfig)) -> LoopbackProvider {
    let mut config = ProviderConfig::default_local();
    config.embed_base_url = base_url.clone();
    config.rerank_base_url = base_url;
    mutate(&mut config);
    LoopbackProvider::from_config(config).expect("the config is valid")
}

#[test]
fn embed_posts_an_openai_compatible_request_without_authorization_on_loopback() {
    let server = MockServer::start(vec![Reply::ok_json(
        r#"{"data":[{"index":1,"embedding":[0.5,0.5]},{"index":0,"embedding":[1.0,0.0]}]}"#,
    )]);
    let provider = provider_for(server.base_url(), |_| {});
    assert!(provider.is_available());

    let embeddings = provider
        .embed(&EmbedRequest::documents(&[
            "uno".to_string(),
            "dos".to_string(),
        ]))
        .expect("the loopback response parses");

    assert_eq!(
        embeddings.len(),
        2,
        "one embedding per input text, in input order"
    );
    assert_eq!(embeddings[0].values(), &[1.0, 0.0]);
    assert_eq!(embeddings[1].values(), &[0.5, 0.5]);

    let requests = server.requests();
    assert_eq!(requests.len(), 1);
    let request = &requests[0];
    assert_eq!(request.method, "POST");
    assert_eq!(request.path, "/v1/embeddings");
    assert_eq!(request.header("content-type"), Some("application/json"));
    assert_eq!(
        request.header("authorization"),
        None,
        "a keyless loopback call carries no Authorization header at all"
    );
    let body = request.body_json();
    assert_eq!(body["model"], "qwen3-embedding");
    assert_eq!(body["input"][0], "uno");
    assert_eq!(body["input"][1], "dos");
}

#[test]
fn a_stated_key_rides_along_even_on_a_loopback_endpoint() {
    let server = MockServer::start(vec![Reply::ok_json(
        r#"{"data":[{"index":0,"embedding":[1.0]}]}"#,
    )]);
    let provider = provider_for(server.base_url(), |config| {
        config.embed_api_key = Some("sk-local".to_string());
    });
    provider
        .embed(&EmbedRequest::new(&["uno".to_string()], EmbedRole::Query))
        .expect("the loopback response parses");
    let requests = server.requests();
    assert_eq!(requests[0].header("authorization"), Some("Bearer sk-local"));
}

#[test]
fn rerank_posts_the_query_and_documents_and_parses_both_score_spellings() {
    let server = MockServer::start(vec![Reply::ok_json(
        r#"{"results":[{"index":1,"relevance_score":0.25},{"document_index":0,"score":0.75}]}"#,
    )]);
    let provider = provider_for(server.base_url(), |_| {});

    let scores = provider
        .rerank(&RerankRequest::new(
            "servidor",
            vec!["uno".to_string(), "dos".to_string()],
        ))
        .expect("the loopback rerank response parses");

    assert_eq!(scores.len(), 2);
    assert_eq!((scores[0].index, scores[0].score), (0, 0.75));
    assert_eq!((scores[1].index, scores[1].score), (1, 0.25));

    let requests = server.requests();
    assert_eq!(requests[0].path, "/v1/rerank");
    assert_eq!(requests[0].header("authorization"), None);
    let body = requests[0].body_json();
    assert_eq!(body["model"], "rerank");
    assert_eq!(body["query"], "servidor");
    assert_eq!(body["documents"][0], "uno");
    assert_eq!(body["documents"][1], "dos");
}

#[test]
fn a_chunked_response_is_decoded_like_a_content_length_one() {
    let server = MockServer::start(vec![Reply::Chunked {
        body: r#"{"data":[{"index":0,"embedding":[0.25,0.75]}]}"#.to_string(),
    }]);
    let provider = provider_for(server.base_url(), |_| {});
    let embeddings = provider
        .embed(&EmbedRequest::documents(&["uno".to_string()]))
        .expect("a chunked body is a normal HTTP/1.1 reply");
    assert_eq!(embeddings[0].values(), &[0.25, 0.75]);
}

#[test]
fn an_empty_batch_or_document_list_makes_no_request_at_all() {
    let server = MockServer::start(vec![Reply::ok_json(r#"{"data":[]}"#)]);
    let provider = provider_for(server.base_url(), |_| {});
    assert!(
        provider
            .embed(&EmbedRequest::documents(&[]))
            .expect("empty batch is a value")
            .is_empty()
    );
    assert!(
        provider
            .rerank(&RerankRequest::new("q", Vec::new()))
            .expect("empty documents is a value")
            .is_empty()
    );
    assert_eq!(server.request_count(), 0);
}

#[test]
fn malformed_embed_responses_are_refused_strictly() {
    let cases: Vec<(&str, &str)> = vec![
        ("{not json", "not JSON"),
        (r#"{"object":"list"}"#, "data"),
        (r#"{"data":[{"index":0,"embedding":[1.0]}]}"#, "count"),
        (
            r#"{"data":[{"index":0,"embedding":[1.0]},{"index":0,"embedding":[0.5]}]}"#,
            "index",
        ),
        (
            r#"{"data":[{"index":0,"embedding":["x"]},{"index":1,"embedding":[1.0]}]}"#,
            "number",
        ),
        (
            r#"{"data":[{"index":0,"embedding":[]},{"index":1,"embedding":[1.0]}]}"#,
            "empty",
        ),
        (
            r#"{"data":[{"index":0,"embedding":[1.0,0.0]},{"index":1,"embedding":[1.0]}]}"#,
            "dimension",
        ),
        (
            r#"{"data":[{"index":0},{"index":1,"embedding":[1.0]}]}"#,
            "embedding",
        ),
    ];
    for (body, expected_detail) in cases {
        let server = MockServer::start(vec![Reply::ok_json(body)]);
        let provider = provider_for(server.base_url(), |_| {});
        let error = provider
            .embed(&EmbedRequest::documents(&[
                "uno".to_string(),
                "dos".to_string(),
            ]))
            .expect_err("a malformed response must never be read as a vector");
        assert!(
            matches!(
                error,
                ProviderError::MalformedResponse {
                    capability: CapabilityKind::Embed,
                    ..
                }
            ),
            "unexpected error for {body}: {error:?}"
        );
        assert!(
            error.to_string().contains(expected_detail),
            "the error must name `{expected_detail}` for {body}, got: {error}"
        );
        assert_eq!(error.degraded_reason(), DegradedReason::ProviderError);
    }
}

#[test]
fn malformed_rerank_responses_are_refused_strictly() {
    let cases: Vec<(&str, &str)> = vec![
        ("[]", "JSON object"),
        ("{}", "results"),
        (r#"{"results":{"index":0}}"#, "results"),
        (
            r#"{"results":[{"index":5,"relevance_score":0.5}]}"#,
            "range",
        ),
        (
            r#"{"results":[{"index":0,"relevance_score":0.5},{"index":0,"score":0.25}]}"#,
            "index",
        ),
        (r#"{"results":[{"index":0}]}"#, "score"),
    ];
    for (body, expected_detail) in cases {
        let server = MockServer::start(vec![Reply::ok_json(body)]);
        let provider = provider_for(server.base_url(), |_| {});
        let error = provider
            .rerank(&RerankRequest::new(
                "q",
                vec!["uno".to_string(), "dos".to_string()],
            ))
            .expect_err("a malformed rerank response must never be read as a score");
        assert!(
            matches!(
                error,
                ProviderError::MalformedResponse {
                    capability: CapabilityKind::Rerank,
                    ..
                }
            ),
            "unexpected error for {body}: {error:?}"
        );
        assert!(
            error.to_string().contains(expected_detail),
            "the error must name `{expected_detail}` for {body}, got: {error}"
        );
        assert_eq!(error.degraded_reason(), DegradedReason::ProviderError);
    }
}

#[test]
fn a_transient_status_is_retried_within_the_retry_budget() {
    let server = MockServer::start(vec![
        Reply::status(500, r#"{"error":"boom"}"#),
        Reply::ok_json(r#"{"data":[{"index":0,"embedding":[1.0]}]}"#),
    ]);
    let provider = provider_for(server.base_url(), |config| {
        config.max_retries = 1;
        config.max_retry_wait = Duration::ZERO;
    });
    let embeddings = provider
        .embed(&EmbedRequest::documents(&["uno".to_string()]))
        .expect("the retry succeeds");
    assert_eq!(embeddings[0].values(), &[1.0]);
    assert_eq!(server.request_count(), 2);
}

#[test]
fn a_non_transient_status_degrades_with_the_status_and_is_not_retried() {
    let server = MockServer::start(vec![Reply::status(400, r#"{"error":"bad request"}"#)]);
    let provider = provider_for(server.base_url(), |config| {
        config.max_retries = 2;
        config.max_retry_wait = Duration::ZERO;
    });
    let error = provider
        .embed(&EmbedRequest::documents(&["uno".to_string()]))
        .expect_err("a 400 is a hard provider error");
    match &error {
        ProviderError::Status {
            capability, status, ..
        } => {
            assert_eq!(*capability, CapabilityKind::Embed);
            assert_eq!(*status, 400);
        }
        other => panic!("expected a status error, got {other:?}"),
    }
    assert!(!error.is_retryable());
    assert_eq!(error.degraded_reason(), DegradedReason::ProviderError);
    assert_eq!(server.request_count(), 1);
}

#[test]
fn a_stalled_server_times_out_explicitly_and_degrades() {
    let server = MockServer::start(vec![Reply::Hang {
        hold: Duration::from_millis(600),
    }]);
    let provider = provider_for(server.base_url(), |config| {
        config.timeout = Duration::from_millis(120);
        config.max_retries = 0;
    });
    let started = Instant::now();
    let error = provider
        .embed(&EmbedRequest::documents(&["uno".to_string()]))
        .expect_err("a stalled server must time out");
    let elapsed = started.elapsed();
    assert!(
        matches!(
            error,
            ProviderError::Timeout {
                capability: CapabilityKind::Embed,
                ..
            }
        ),
        "expected a timeout, got {error:?}"
    );
    assert!(
        elapsed < Duration::from_millis(500),
        "the configured timeout bounds the call, took {elapsed:?}"
    );
    assert_eq!(error.degraded_reason(), DegradedReason::ProviderError);
    assert!(!error.is_retryable());
}

#[test]
fn a_refused_connection_is_a_transport_error_not_a_panic() {
    let port = {
        let listener = std::net::TcpListener::bind(("127.0.0.1", 0)).expect("bind loopback");
        let port = listener.local_addr().expect("local addr").port();
        drop(listener);
        port
    };
    let provider = provider_for(format!("http://127.0.0.1:{port}/v1"), |config| {
        config.timeout = Duration::from_millis(500);
        config.max_retries = 0;
    });
    let error = provider
        .rerank(&RerankRequest::new("q", vec!["uno".to_string()]))
        .expect_err("a dead endpoint is a reported error");
    assert!(
        matches!(
            error,
            ProviderError::Transport {
                capability: CapabilityKind::Rerank,
                ..
            }
        ),
        "expected a transport error, got {error:?}"
    );
    assert_eq!(error.degraded_reason(), DegradedReason::ProviderError);
}

#[test]
fn a_remote_endpoint_with_a_key_is_refused_by_the_std_loopback_client_before_any_socket() {
    let provider = provider_for("https://api.nan.builders/v1".to_string(), |config| {
        config.local_only = false;
        config.embed_api_key = Some("sk-remote".to_string());
        config.rerank_api_key = Some("sk-remote".to_string());
        config.timeout = Duration::from_millis(500);
    });
    assert!(provider.is_available());

    let embed_error = provider
        .embed(&EmbedRequest::documents(&["uno".to_string()]))
        .expect_err("the std client speaks to loopback only");
    assert!(
        matches!(
            embed_error,
            ProviderError::EndpointNotLoopback {
                capability: CapabilityKind::Embed,
                ..
            }
        ),
        "expected a loopback-only refusal, got {embed_error:?}"
    );
    assert!(embed_error.to_string().contains("api.nan.builders/v1"));

    let rerank_error = provider
        .rerank(&RerankRequest::new("q", vec!["uno".to_string()]))
        .expect_err("the std client speaks to loopback only");
    assert!(matches!(
        rerank_error,
        ProviderError::EndpointNotLoopback {
            capability: CapabilityKind::Rerank,
            ..
        }
    ));
}

#[test]
fn an_https_loopback_endpoint_is_refused_by_the_std_plain_http_client() {
    let provider = provider_for("https://localhost:8082/v1".to_string(), |_| {});
    let error = provider
        .embed(&EmbedRequest::documents(&["uno".to_string()]))
        .expect_err("the std client has no TLS");
    assert!(
        matches!(
            error,
            ProviderError::Unsupported {
                capability: CapabilityKind::Embed,
                ..
            }
        ),
        "expected an unsupported-transport refusal, got {error:?}"
    );
    assert!(error.to_string().contains("https"));
}

#[test]
fn is_available_is_cheap_and_never_probes_the_network() {
    let port = {
        let listener = std::net::TcpListener::bind(("127.0.0.1", 0)).expect("bind loopback");
        let port = listener.local_addr().expect("local addr").port();
        drop(listener);
        port
    };
    let provider = provider_for(format!("http://127.0.0.1:{port}/v1"), |_| {});
    let started = Instant::now();
    assert!(provider.is_available());
    assert!(started.elapsed() < Duration::from_millis(50));
}

#[test]
fn the_provider_name_and_fingerprints_never_carry_a_secret() {
    let provider = provider_for("http://127.0.0.1:8082/v1".to_string(), |config| {
        config.embed_api_key = Some("sk-secret".to_string());
        config.rerank_api_key = Some("sk-secret".to_string());
    });
    assert_eq!(provider.name(), "loopback");
    assert!(!provider.embed_fingerprint().contains("sk-secret"));
    assert!(!provider.rerank_fingerprint().contains("sk-secret"));
    assert_eq!(
        provider.embed_fingerprint(),
        "loopback:qwen3-embedding:http://127.0.0.1:8082/v1"
    );
    assert_eq!(
        provider.rerank_fingerprint(),
        "loopback:rerank:http://127.0.0.1:8082/v1"
    );
}

#[test]
fn partial_reads_cannot_restart_the_embedding_budget() {
    use std::io::{Read, Write};
    let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
    let provider = provider_for(
        format!("http://{}/v1", listener.local_addr().unwrap()),
        |c| c.timeout = Duration::from_millis(200),
    );
    let server = std::thread::spawn(move || {
        let (mut stream, _) = listener.accept().unwrap();
        let mut request = [0; 4096];
        assert!(stream.read(&mut request).unwrap() > 0);
        let body = r#"{"data":[{"index":0,"embedding":[1.0]}]}"#;
        write!(
            stream,
            "HTTP/1.1 200 OK\r\nContent-Length: {}\r\n\r\n",
            body.len()
        )
        .unwrap();
        for chunk in body.as_bytes().chunks(5) {
            std::thread::sleep(Duration::from_millis(55));
            if stream.write_all(chunk).is_err() {
                break;
            }
        }
    });
    let result = provider.embed(&EmbedRequest::documents(&["hello".into()]));
    server.join().unwrap();
    assert!(
        matches!(
            result,
            Err(ProviderError::Timeout {
                capability: CapabilityKind::Embed,
                after_ms: 200,
                ..
            })
        ),
        "{result:?}"
    );
}

#[test]
fn retry_wait_must_fit_the_embedding_budget() {
    let server = MockServer::start(vec![
        Reply::status(503, "busy"),
        Reply::ok_json(r#"{"data":[{"index":0,"embedding":[1.0]}]}"#),
    ]);
    let provider = provider_for(server.base_url(), |c| {
        c.timeout = Duration::from_millis(150)
    });
    let error = provider
        .embed(&EmbedRequest::documents(&["hello".into()]))
        .unwrap_err();
    assert!(matches!(
        error,
        ProviderError::Timeout { after_ms: 150, .. }
    ));
    assert_eq!(error.degraded_reason(), DegradedReason::ProviderError);
    assert_eq!(server.request_count(), 1);
}
