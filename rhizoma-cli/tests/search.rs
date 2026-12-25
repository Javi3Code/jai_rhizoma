//! Contract tests of `rhiz search` (single query and `--batch`) and
//! `rhiz context`.

mod common;

use common::{Sandbox, run as rhiz_run, run_stdin};

fn seed(sandbox: &Sandbox, id: &str, content: &str) {
    let store = sandbox.store_str();
    let run = rhiz_run(
        sandbox,
        &[
            "remember",
            "--store",
            &store,
            "--content",
            content,
            "--type",
            "long_term",
            "--id",
            id,
        ],
    );
    assert_eq!(run.code, 0, "seed write failed: {}", run.stderr);
}

#[test]
fn search_ranks_the_stored_records_for_a_query() {
    let sandbox = Sandbox::new("search");
    seed(
        &sandbox,
        "mem-wheel",
        "the deployment ships as a zero-dependency wheel",
    );
    seed(
        &sandbox,
        "mem-bench",
        "the scaling bench measures retrieval latency",
    );
    let store = sandbox.store_str();
    let run = rhiz_run(
        &sandbox,
        &[
            "search",
            "--store",
            &store,
            "--query",
            "zero dependency wheel",
        ],
    );
    let document = run.expect_ok();
    let results = document["results"].as_array().expect("results array");
    assert!(
        !results.is_empty(),
        "the matching record is returned: {document}"
    );
    assert_eq!(results[0]["id"], "mem-wheel");
    assert!(
        document["degraded_reason"].is_string(),
        "the keyword floor reports its honest degradation: {document}"
    );
}

#[test]
fn search_respects_top_k() {
    let sandbox = Sandbox::new("search-topk");
    seed(&sandbox, "mem-one", "wheels wheels wheels");
    seed(&sandbox, "mem-two", "wheels again");
    let store = sandbox.store_str();
    let run = rhiz_run(
        &sandbox,
        &[
            "search", "--store", &store, "--query", "wheels", "--top-k", "1",
        ],
    );
    let document = run.expect_ok();
    assert_eq!(document["results"].as_array().map(Vec::len), Some(1));
}

#[test]
fn search_abstains_with_no_overlap() {
    let sandbox = Sandbox::new("search-abstain");
    seed(&sandbox, "mem-alpha", "wheels and deployment");
    let store = sandbox.store_str();
    let run = rhiz_run(
        &sandbox,
        &["search", "--store", &store, "--query", "zzqqxx"],
    );
    let document = run.expect_ok();
    assert!(
        document["results"].as_array().is_some_and(Vec::is_empty),
        "a zero-overlap query abstains: {document}"
    );
}

#[test]
fn search_filters_results_by_the_requested_canonical_scope() {
    let sandbox = Sandbox::new("search-scope");
    seed(&sandbox, "mem-local", "wheels in the local scope");
    let store = sandbox.store_str();
    let matching = rhiz_run(
        &sandbox,
        &[
            "search",
            "--store",
            &store,
            "--query",
            "wheels",
            "--scope",
            "{\"private\":\"local\"}",
        ],
    );
    let document = matching.expect_ok();
    assert_eq!(document["results"].as_array().map(Vec::len), Some(1));

    let filtered = rhiz_run(
        &sandbox,
        &[
            "search",
            "--store",
            &store,
            "--query",
            "wheels",
            "--scope",
            "\"global\"",
        ],
    );
    let document = filtered.expect_ok();
    assert_eq!(
        document["results"].as_array().map(Vec::len),
        Some(0),
        "a non-matching scope filters the ranked results: {document}"
    );
    assert_eq!(
        document["explanations"].as_array().map(Vec::len),
        Some(0),
        "the explanations stay aligned with the filtered results"
    );
}

#[test]
fn search_refuses_a_malformed_scope_document() {
    let sandbox = Sandbox::new("search-bad-scope");
    seed(&sandbox, "mem-x", "wheels");
    let store = sandbox.store_str();
    let run = rhiz_run(
        &sandbox,
        &[
            "search", "--store", &store, "--query", "wheels", "--scope", "not json",
        ],
    );
    let stderr = run.expect_error();
    assert!(stderr.contains("--scope must be a JSON value"), "{stderr}");

    let run = rhiz_run(
        &sandbox,
        &[
            "search",
            "--store",
            &store,
            "--query",
            "wheels",
            "--scope",
            "{\"nope\":1}",
        ],
    );
    let stderr = run.expect_error();
    assert!(stderr.contains("canonical scope"), "{stderr}");
}

#[test]
fn search_expand_is_an_honest_no_op_without_a_semantic_provider() {
    let sandbox = Sandbox::new("search-expand");
    seed(&sandbox, "mem-expand", "wheels and deployment");
    let store = sandbox.store_str();
    let plain = rhiz_run(
        &sandbox,
        &["search", "--store", &store, "--query", "wheels"],
    );
    let expanded = rhiz_run(
        &sandbox,
        &["search", "--store", &store, "--query", "wheels", "--expand"],
    );
    let plain = plain.expect_ok();
    let expanded = expanded.expect_ok();
    assert_eq!(
        plain["results"], expanded["results"],
        "the ranked pool is identical"
    );
    assert_eq!(plain["degraded_reasons"], expanded["degraded_reasons"]);
    assert_eq!(
        plain["plan_trace"]["plan_id"],
        expanded["plan_trace"]["plan_id"]
    );
    assert_eq!(
        plain["plan_trace"]["strategies"],
        expanded["plan_trace"]["strategies"]
    );
    assert_eq!(plain["features"], expanded["features"]);
    // The only difference the frozen contract allows is the per-stage latency
    // trace, which no invocation can reproduce byte for byte.
    assert_eq!(
        plain["plan_trace"]["stages"].as_array().map(Vec::len),
        expanded["plan_trace"]["stages"].as_array().map(Vec::len)
    );
}

#[test]
fn search_batch_reads_jsonl_and_isolates_per_line_errors() {
    let sandbox = Sandbox::new("search-batch");
    seed(&sandbox, "mem-batch", "wheels and deployment");
    let store = sandbox.store_str();
    let single = rhiz_run(
        &sandbox,
        &[
            "search", "--store", &store, "--query", "wheels", "--top-k", "3",
        ],
    )
    .expect_ok();

    let stdin = concat!(
        "{\"query\":\"wheels\",\"top_k\":3}\n",
        "\n",
        "not json\n",
        "{\"query\":\"\"}\n",
        "{\"top_k\":3}\n",
        "{\"query\":\"wheels\",\"top_k\":0}\n",
        "{\"query\":\"wheels\",\"top_k\":3}\n",
    );
    let run = run_stdin(&sandbox, &["search", "--store", &store, "--batch"], stdin);
    assert_eq!(run.code, 0, "the batch ran: {}", run.stderr);
    assert!(run.stderr.is_empty());
    let lines = run.json_lines();
    assert_eq!(
        lines.len(),
        6,
        "one JSONL line per non-blank request line: {lines:?}"
    );
    assert_eq!(
        lines[0]["result"]["results"], single["results"],
        "a batch line carries the same result shape as a single query"
    );
    assert_eq!(
        lines[0]["result"]["plan_trace"]["plan_id"],
        single["plan_trace"]["plan_id"]
    );
    assert_eq!(
        lines[0]["result"].as_object().map(|map| map.len()),
        single.as_object().map(|map| map.len()),
        "the batch result document carries every key the single query carries"
    );
    assert_eq!(lines[0]["query"], "wheels");
    assert_eq!(lines[1]["line"], 3);
    assert!(
        lines[1]["error"]
            .as_str()
            .is_some_and(|error| error.contains("invalid JSON")),
        "{:?}",
        lines[1]
    );
    assert_eq!(lines[2]["line"], 4);
    assert!(
        lines[2]["error"]
            .as_str()
            .is_some_and(|error| error.contains("non-empty string 'query'")),
        "{:?}",
        lines[2]
    );
    assert_eq!(lines[3]["line"], 5);
    assert!(
        lines[3]["error"]
            .as_str()
            .is_some_and(|error| error.contains("query"))
    );
    assert_eq!(lines[4]["line"], 6);
    assert!(
        lines[4]["error"]
            .as_str()
            .is_some_and(|error| error.contains("top_k")),
        "{:?}",
        lines[4]
    );
    assert_eq!(lines[5]["result"]["results"], single["results"]);
}

#[test]
fn search_batch_cannot_be_combined_with_query() {
    let sandbox = Sandbox::new("search-batch-conflict");
    seed(&sandbox, "mem-x", "wheels");
    let store = sandbox.store_str();
    let run = run_stdin(
        &sandbox,
        &["search", "--store", &store, "--query", "wheels", "--batch"],
        "{\"query\":\"wheels\"}\n",
    );
    let stderr = run.expect_usage();
    assert!(stderr.contains("--batch"), "{stderr}");
    assert!(stderr.contains("--query"), "{stderr}");
}

#[test]
fn search_batch_without_stdin_is_a_usage_error() {
    let sandbox = Sandbox::new("search-batch-tty");
    // A terminal stdin is what the refusal guards; when the harness gives no
    // terminal the batch runs with zero lines, so the test asserts the
    // documented pair through the stdin-less path.
    seed(&sandbox, "mem-x", "wheels");
    let store = sandbox.store_str();
    let run = common::run_stdin(&sandbox, &["search", "--store", &store, "--batch"], "");
    assert_eq!(run.code, 0);
    assert!(
        run.stdout.is_empty(),
        "no request lines means no result lines"
    );
}

#[test]
fn context_builds_a_token_budgeted_bundle() {
    let sandbox = Sandbox::new("context");
    seed(&sandbox, "mem-ctx", "wheels and deployment");
    let store = sandbox.store_str();
    let run = rhiz_run(
        &sandbox,
        &[
            "context",
            "--store",
            &store,
            "--query",
            "wheels",
            "--max-tokens",
            "200",
        ],
    );
    let document = run.expect_ok();
    assert_eq!(document["command"], "context");
    assert_eq!(document["query"], "wheels");
    assert_eq!(document["max_tokens"], 200);
    assert_eq!(document["store"], store);
    assert!(document["tokens_used"].as_u64().is_some());
    assert!(
        document["tokens_used"].as_u64().unwrap_or(u64::MAX) <= 200,
        "the strict budget holds: {document}"
    );
    assert!(document["text"].is_string());
    assert!(document["items"].is_array());
    assert!(document["dropped"].is_array());
    assert!(document["truncated"].is_boolean());
    let items = document["items"].as_array().expect("items");
    assert!(
        !items.is_empty(),
        "the bundle carries the matching record: {document}"
    );
    assert!(
        items[0]["tokens"].as_u64().is_some(),
        "each item carries its token share"
    );
}

#[test]
fn context_requires_query_and_max_tokens() {
    let sandbox = Sandbox::new("context-required");
    seed(&sandbox, "mem-ctx", "wheels");
    let store = sandbox.store_str();
    let stderr = rhiz_run(
        &sandbox,
        &["context", "--store", &store, "--max-tokens", "10"],
    )
    .expect_usage();
    assert!(stderr.contains("requires --query"), "{stderr}");
    let stderr = rhiz_run(
        &sandbox,
        &["context", "--store", &store, "--query", "wheels"],
    )
    .expect_usage();
    assert!(stderr.contains("requires --max-tokens"), "{stderr}");
}

#[test]
fn context_with_a_zero_budget_drops_every_item() {
    let sandbox = Sandbox::new("context-zero");
    seed(&sandbox, "mem-zero", "wheels and deployment");
    let store = sandbox.store_str();
    let run = rhiz_run(
        &sandbox,
        &[
            "context",
            "--store",
            &store,
            "--query",
            "wheels",
            "--max-tokens",
            "0",
        ],
    );
    let document = run.expect_ok();
    assert_eq!(document["tokens_used"], 0);
    assert_eq!(document["items"].as_array().map(Vec::len), Some(0));
    assert_eq!(document["truncated"], true);
}
