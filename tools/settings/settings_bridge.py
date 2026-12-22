import json
import os
import re
import sys
from urllib.parse import urlparse
from typing import Any, Dict, List, Optional, Union

# Mapping of setting keys to environment variable names
# This is the single source of truth for the bridge.
MAPPING = {
    "provider": "NAN_PROVIDER",
    "fusion": "NAN_FUSION",
    "rerankDepth": "NAN_RERANK_DEPTH",
    "topK": "NAN_TOP_K",
    "cachePath": "NAN_CACHE_PATH",
    # The rerank cache is its own file with its own variable; a plugin user who can
    # move `cachePath` must be able to move the scores it sits beside, instead of
    # being stuck with the default next to the embedding cache.
    "rerankCachePath": "NAN_RERANK_CACHE_PATH",
    "engramDb": "NAN_ENGRAM_DB",
    "useEngramCandidates": "NAN_USE_ENGRAM_CANDIDATES",
    "telemetryPath": "NAN_TELEMETRY_PATH",
    "telemetryMaxBytes": "NAN_TELEMETRY_MAX_BYTES",
    "timeoutSeconds": "NAN_TIMEOUT",
    "maxRetries": "NAN_MAX_RETRIES",
    # Each retrieval capability can be served by a different OpenAI-compatible
    # server. These are deliberately last: a settings file that only uses the
    # legacy keys emits exactly the lines it emitted before, in the same order.
    "embedBaseUrl": "NAN_EMBED_BASE_URL",
    "embedModel": "NAN_EMBED_MODEL",
    # The query-side task instruction. It sits with the embed keys because that is
    # where it acts, and placing it here moves no existing line: a key that is
    # absent or null emits nothing, and the keys a settings file does set keep
    # their order.
    "embedInstruction": "NAN_EMBED_INSTRUCTION",
    # The pre-embedding text cap. It sits beside the instruction because both act
    # on the embedding path, and placing it here moves no existing line: a key
    # that is absent or null emits nothing.
    "embedMaxChars": "NAN_EMBED_MAX_CHARS",
    "rerankBaseUrl": "NAN_RERANK_BASE_URL",
    "rerankModel": "NAN_RERANK_MODEL",
    # The generic, vendor-neutral family (T1). Appended deliberately last: a
    # settings file that only sets legacy keys emits exactly the lines it emitted
    # before, in the same order, and each generic key is silent when absent or
    # null. When a file sets both spellings both lines are printed, and the
    # generic one wins -- `src/provider_config.py` resolves `RHIZOMA_*` first
    # (the Rhizoma rebrand, T1; `JAI_CTX_*` keeps resolving through the legacy
    # fallback, S4).
    "jaiProvider": "RHIZOMA_PROVIDER",
    "jaiEmbedBaseUrl": "RHIZOMA_EMBED_BASE_URL",
    "jaiEmbedModel": "RHIZOMA_EMBED_MODEL",
    "jaiRerankBaseUrl": "RHIZOMA_RERANK_BASE_URL",
    "jaiRerankModel": "RHIZOMA_RERANK_MODEL",
    "jaiTimeoutSeconds": "RHIZOMA_TIMEOUT",
    "jaiMaxRetries": "RHIZOMA_MAX_RETRIES",
    # Whole seconds, like `timeoutSeconds`: the environment accepts a fraction,
    # the settings surface asks for a number a human can verify at a glance.
    "jaiMaxRetryWaitSeconds": "RHIZOMA_MAX_RETRY_WAIT",
    "jaiStrict": "RHIZOMA_STRICT",
    # The local-only guard (S9, T6). It sits with `jaiStrict` because both are
    # boolean guards over one capability family, and it is inserted here rather
    # than appended at the end so every position-pinned line order test keeps
    # passing: the bridge prints one line per key a settings file actually
    # sets, so a key no file mentions moves no existing line wherever it sits.
    "localOnly": "RHIZOMA_LOCAL_ONLY",
    # The two capability switches the resolver declares but the bridge never
    # mapped until the audit backlog (audit-2026-12 S3): `modelPlacement` and
    # `outputGuardrail` are read by src/capabilities.py on the heads
    # RHIZOMA_MODEL_PLACEMENT / RHIZOMA_OUTPUT_GUARDRAIL, so a settings file
    # carrying them used to fail bridge validation with an unknown-key error --
    # the caveat the Pi README documented until this mapping landed. Placement:
    # the candidate-expansion neighbourhood and the tail are pinned by
    # tests/test_capabilities.py and tests/test_provider_config.py, so the pair
    # follows the "beside the family" rule as far as the pins allow -- right
    # after the `localOnly` guard, inside the RHIZOMA_* tail block -- and moves
    # no existing line: null and an absent key emit nothing.
    "modelPlacement": "RHIZOMA_MODEL_PLACEMENT",
    "outputGuardrail": "RHIZOMA_OUTPUT_GUARDRAIL",
    # The standalone candidate store (audit-2026-12 S4): the LocalStore path that
    # lets Rhizoma run without Engram. Placement: every `RHIZOMA_*` key forms one
    # contiguous tail of this mapping (pinned by
    # test_the_generic_settings_keys_are_appended_and_silent_when_absent), and the
    # tool-switch tail from `enableFindRelated` on is position-pinned by
    # tests/test_capabilities.py, so this candidate key takes the last free slot
    # inside the `RHIZOMA_*` region -- right after the capability guards, before the
    # tool switches -- rather than beside the `NAN_*` candidate keys at the head,
    # where it would split the tail. `null` and an absent key emit nothing, so a
    # settings file that never mentions it emits exactly the lines it emitted
    # before.
    "localStorePath": "RHIZOMA_LOCAL_STORE_PATH",
    # Gaia, the opt-in symbolic memory caretaker (gaia.md G2): the caretaker's
    # own configuration family. Placement: inside the `RHIZOMA_*` tail, right
    # after the standalone `localStorePath` (the storage-path key the caretaker
    # also reads as a store fallback) and before the tool-switch tail, so the
    # position-pinned tails cannot move -- the bridge prints one line per key a
    # settings file actually sets, so a key no file mentions moves no existing
    # line wherever it sits, and `null` emits nothing. No credential ships in
    # this family: the agent's key stays in the environment
    # (RHIZOMA_GAIA_AGENT_API_KEY, legacy NAN_API_KEY), and the credential-name
    # detector below refuses credential-shaped names exactly as before.
    "gaiaEnabled": "RHIZOMA_GAIA_ENABLED",
    "gaiaStorePath": "RHIZOMA_GAIA_STORE_PATH",
    "gaiaStateDir": "RHIZOMA_GAIA_STATE_DIR",
    "gaiaBatchSize": "RHIZOMA_GAIA_BATCH_SIZE",
    "gaiaMaxStateBytes": "RHIZOMA_GAIA_MAX_STATE_BYTES",
    "gaiaAgentModel": "RHIZOMA_GAIA_AGENT_MODEL",
    "gaiaAgentBaseUrl": "RHIZOMA_GAIA_AGENT_BASE_URL",
    # Per-tool switches (T2): one variable per tool, named after it, appended last
    # for the same reason as the generic family -- a settings file that never
    # mentions them keeps emitting exactly the lines it emitted before.
    "enableSmartSearch": "RHIZOMA_ENABLE_SMART_SEARCH",
    "enableFindRelated": "RHIZOMA_ENABLE_FIND_RELATED",
    # Per-tool switches for the four tools that shipped without one
    # (product-evolution E7, S15/S17): the switch generalises from the two
    # shipped tool flags to every published tool. Placement rule: a new key is
    # mapped beside the family it belongs to -- here, immediately after the two
    # shipped tool flags, NOT appended at the end -- following the `localOnly`
    # precedent above: the bridge prints one line per key a settings file
    # actually sets, so a key no file mentions moves no existing line wherever
    # it sits, and `null` (or an absent key) emits nothing. A settings file
    # that never mentions these four keeps emitting exactly the lines it
    # emitted before, and the position-pinned line-order tests cannot move.
    "enableBuildContext": "RHIZOMA_ENABLE_BUILD_CONTEXT",
    "enableProspectiveDue": "RHIZOMA_ENABLE_PROSPECTIVE_DUE",
    "enableTransactiveWhoKnows": "RHIZOMA_ENABLE_TRANSACTIVE_WHO_KNOWS",
    "enableSchemaDerive": "RHIZOMA_ENABLE_SCHEMA_DERIVE",
    # The candidate-expansion capability switch (product-evolution E3b,
    # S13/S15): not a tool switch -- it governs whether smart_search may merge
    # a bounded semantic corpus into the candidate pool. Same placement rule
    # as the four tool switches above: mapped beside the family it belongs to,
    # after `enableSchemaDerive` and before `rhizomaMode`, so the position-
    # pinned tail of older installs cannot move; `null` and an absent key both
    # mean the documented default (off), so a settings file that never mentions
    # it emits no line.
    "candidateExpansion": "RHIZOMA_CANDIDATE_EXPANSION",
    # The rebrand key (rhizoma-rebrand T2): the new head name for the retrieval
    # mode, mapped to the same variable as the legacy `jaiContextMode` below.
    # Inserted immediately BEFORE the legacy key so the position-pinned
    # line-order guards of older installs do not move: `jaiContextMode` stays
    # the third-from-last mapped key, and a settings file that never mentions
    # `rhizomaMode` emits exactly the lines it emitted before. Edge case, by
    # construction of the additive change: a file that sets BOTH spellings
    # prints `RHIZOMA_MODE` twice and the legacy line wins in the environment;
    # the extension's own read falls the other way (rhizomaMode first), so the
    # two surfaces agree only for files that set one key — the shipped shape.
    "rhizomaMode": "RHIZOMA_MODE",
    # Legacy key (S4): kept accepted as the pre-rename spelling; it maps to the
    # same variable as `rhizomaMode`, above, so an existing settings file keeps
    # working whether or not it was migrated.
    "jaiContextMode": "RHIZOMA_MODE",
    # The two files full mode owns (T4). T3 shipped these two names as
    # environment-only, so a settings-file user could switch the module to `full`
    # and could not move the write; these keys close that. Appended last for the
    # same reason as the three families above -- a settings file that never
    # mentions them keeps emitting exactly the lines it emitted before, and
    # `null` (what the shipped example holds) emits nothing.
    "jaiWikiPath": "RHIZOMA_WIKI_PATH",
    "jaiSidecarPath": "RHIZOMA_SIDECAR_PATH",
    # The keyword-index opt-in (P3b) as a shipped-transport surface, on the
    # RHIZOMA_ANN pattern: the resolver (src/rhizoma_core.py,
    # resolve_keyword_index) reads the literal `1` and nothing else, so this
    # key joins `jaiStrict` in STRICT_SETTINGS and prints `1`/`0` -- a
    # `true`/`false` spelling would be a silent no-op. Appended last for the
    # same reason as the families above: a settings file that never mentions
    # it emits exactly the lines it emitted before, and `null` (what the
    # shipped example holds) emits nothing.
    "keywordIndex": "RHIZOMA_KEYWORD_INDEX",
    # The Engram bound opt-in (odd/tasks/s6-backlog.md, T1 / S1) on the same
    # literal-1 pattern as `keywordIndex`: the resolver (src/sources.py,
    # resolve_engram_bound) reads the literal `1` and nothing else, so this key
    # joins `jaiStrict` and `keywordIndex` in STRICT_SETTINGS and prints
    # `1`/`0` -- a `true`/`false` spelling would be a silent no-op. Appended
    # last, after `keywordIndex`, for the same reason as the families above: a
    # settings file that never mentions it emits exactly the lines it emitted
    # before, and `null` (what the golden example file holds) emits nothing.
    "engramBound": "RHIZOMA_ENGRAM_BOUND",
}

# Schema for validation
SCHEMA = {
    "provider": {"type": "string", "enum": ["auto", "nan", "keyword", "openai"]},
    "fusion": {"type": "string", "enum": ["weighted", "rrf", "gated"]},
    "rerankDepth": {"type": "integer", "min": 1},
    "topK": {"type": "integer", "min": 1},
    "cachePath": {"type": "string", "nullable": True},
    # A filesystem path, not an endpoint: deliberately no "format": "url", so
    # `-`, `off` and a relative path stay legal. A path is not a secret either, so
    # the name must pass the credential detector untouched (it does: its trailing
    # word is `Path`, not a credential word).
    "rerankCachePath": {"type": "string", "nullable": True},
    "engramDb": {"type": "string", "nullable": True},
    "useEngramCandidates": {"type": "boolean"},
    # The standalone LocalStore path (audit-2026-12 S4): a filesystem path, not
    # an endpoint, so deliberately no "format": "url" -- `-`, a `~` path and a
    # relative one stay legal, exactly like `cachePath`. `null` emits nothing and
    # leaves the shipped Engram candidate path as the default.
    "localStorePath": {"type": "string", "nullable": True},
    # Gaia, the opt-in memory caretaker (gaia.md G2): one nullable key per
    # caretaker setting, each shaped like the family it resembles -- the switch
    # like `localOnly`, the paths like `localStorePath` (a path, not an
    # endpoint: no "format": "url"), the budgets like `telemetryMaxBytes`, the
    # agent endpoint like `embedBaseUrl`. `null` and an absent key both mean
    # the documented default (the caretaker off, the store at the documented
    # default path), so a settings file that never mentions them emits no line.
    "gaiaEnabled": {"type": "boolean", "nullable": True},
    "gaiaStorePath": {"type": "string", "nullable": True},
    "gaiaStateDir": {"type": "string", "nullable": True},
    "gaiaBatchSize": {"type": "integer", "min": 1, "nullable": True},
    "gaiaMaxStateBytes": {"type": "integer", "min": 1, "nullable": True},
    "gaiaAgentModel": {"type": "string", "nullable": True},
    "gaiaAgentBaseUrl": {"type": "string", "format": "url", "nullable": True},
    "telemetryPath": {"type": "string", "nullable": True},
    "telemetryMaxBytes": {"type": "integer", "min": 1024, "nullable": True},
    "timeoutSeconds": {"type": "integer", "min": 1},
    "maxRetries": {"type": "integer", "min": 0},
    # Endpoint keys: nullable, so an untouched install keeps both capabilities
    # on the shared fallback and only the server the user names moves.
    # "format": "url" means an http(s) URL without embedded credentials.
    "embedBaseUrl": {"type": "string", "format": "url", "nullable": True},
    "embedModel": {"type": "string", "nullable": True},
    # Free text -- an instruction sentence, not a path and not an endpoint -- so
    # deliberately no "format": "url". `null` (what the shipped example holds)
    # emits nothing and leaves the instruction off.
    "embedInstruction": {"type": "string", "nullable": True},
    # An integer, deliberately with no "min": the provider reads any
    # non-positive value as "cap off" (src/providers.py,
    # resolve_embed_max_chars), so `0` and a negative number are legal ways to
    # state off and only a positive integer turns the cap on. What the schema
    # does enforce is the shape, because a quoted number would reach the
    # environment as text the provider cannot parse and silently mean off.
    "embedMaxChars": {"type": "integer", "nullable": True},
    "rerankBaseUrl": {"type": "string", "format": "url", "nullable": True},
    "rerankModel": {"type": "string", "nullable": True},
    # The generic family mirrors the legacy keys' shapes exactly. An endpoint is
    # still an http(s) URL without embedded credentials; a model id is free text;
    # the shared policy numbers are the same integers.
    "jaiProvider": {
        "type": "string",
        "enum": ["auto", "nan", "keyword", "openai"],
        "nullable": True,
    },
    "jaiEmbedBaseUrl": {"type": "string", "format": "url", "nullable": True},
    "jaiEmbedModel": {"type": "string", "nullable": True},
    "jaiRerankBaseUrl": {"type": "string", "format": "url", "nullable": True},
    "jaiRerankModel": {"type": "string", "nullable": True},
    "jaiTimeoutSeconds": {"type": "integer", "min": 1, "nullable": True},
    "jaiMaxRetries": {"type": "integer", "min": 0, "nullable": True},
    "jaiMaxRetryWaitSeconds": {"type": "integer", "min": 0, "nullable": True},
    # A switch, and the only key whose printed text is not `true`/`false`: see
    # `env_value`, because the resolver reads the literal `1` and nothing else.
    "jaiStrict": {"type": "boolean", "nullable": True},
    # The local-only guard (S9, T6): a nullable boolean like `jaiStrict`, but
    # its printed `true`/`false` are exactly the spellings `resolve_local_only`
    # honours, so it keeps the ordinary boolean text instead of the literal `1`.
    "localOnly": {"type": "boolean", "nullable": True},
    # The two capability switches (audit-2026-12 S3), the same nullable boolean
    # as `candidateExpansion`: null and absent both mean the documented default
    # (off), and the printed true/false are exactly the spellings
    # src/capabilities.py accepts on RHIZOMA_MODEL_PLACEMENT /
    # RHIZOMA_OUTPUT_GUARDRAIL.
    "modelPlacement": {"type": "boolean", "nullable": True},
    "outputGuardrail": {"type": "boolean", "nullable": True},
    # Per-tool switches (T2). `null` and absent both mean "load it": the shipped
    # behaviour is every tool registered, so an untouched settings file emits no
    # line and the tool list cannot shrink by accident. `false` is the only value
    # that removes a tool (`tools/mcp/rhizoma_mcp.py`, `tool_enabled`). The four
    # keys appended after the two shipped ones generalise the switch to every
    # published tool (product-evolution E7, S15/S17), with the same shape.
    "enableSmartSearch": {"type": "boolean", "nullable": True},
    "enableFindRelated": {"type": "boolean", "nullable": True},
    "enableBuildContext": {"type": "boolean", "nullable": True},
    "enableProspectiveDue": {"type": "boolean", "nullable": True},
    "enableTransactiveWhoKnows": {"type": "boolean", "nullable": True},
    "enableSchemaDerive": {"type": "boolean", "nullable": True},
    # The candidate-expansion capability switch (product-evolution E3b): the
    # same nullable boolean as the tool switches; `null` and an absent key both
    # mean the documented default (off), and the printed `true`/`false` are
    # exactly the spellings the resolver accepts.
    "candidateExpansion": {"type": "boolean", "nullable": True},
    # The retrieval mode (T3). Two names and no third: an unknown value makes
    # `src/rhizoma.resolve_mode` raise, so the settings file must
    # refuse it at load time instead of handing the module a value it would
    # crash on. `null` emits nothing and resolves to `read`, today's behaviour.
    # `jaiContextMode` is the legacy spelling (S4); `rhizomaMode` is the rebrand
    # head (rhizoma-rebrand T2) and carries the identical shape.
    "jaiContextMode": {
        "type": "string",
        "enum": ["read", "full"],
        "nullable": True,
    },
    "rhizomaMode": {
        "type": "string",
        "enum": ["read", "full"],
        "nullable": True,
    },
    # The two write locations (T4). A filesystem path, not an endpoint:
    # deliberately no "format": "url", so `-`, `off`, a `~` path and a relative
    # one stay legal, and the module expands `~` itself. `null` emits nothing and
    # keeps the defaults under `~/.engram/smart-retrieval/jai-context/`.
    "jaiWikiPath": {"type": "string", "nullable": True},
    "jaiSidecarPath": {"type": "string", "nullable": True},
    "reviewMode": {"type": "boolean", "nullable": True},
    # Plugin-level switches: they decide HOW the capability is registered, so
    # they intentionally have no environment mapping.
    "enabled": {"type": "boolean"},
    "repoRoot": {"type": "string", "nullable": True},
    "transport": {"type": "string", "enum": ["native", "mcp"]},
    # The keyword-index opt-in (P3b): a nullable boolean like `jaiStrict`,
    # and it joins `jaiStrict` in STRICT_SETTINGS because the resolver reads
    # the literal `1` and nothing else -- the printed `1`/`0` are exactly the
    # spellings src/rhizoma_core.resolve_keyword_index honours. `null` and an
    # absent key both mean the documented default (off), so a settings file
    # that never mentions it emits no line. Appended last, matching the
    # append-last discipline of the MAPPING family above -- and the position
    # is a driver, not a style choice: Python dicts preserve insertion order,
    # so moving this entry would change the observable iteration order for
    # any consumer that iterates SCHEMA. The move to the end was intentional;
    # do not reorder it as a cosmetic change.
    "keywordIndex": {"type": "boolean", "nullable": True},
    # The Engram bound opt-in (odd/tasks/s6-backlog.md, T1 / S1): the same
    # nullable boolean as `keywordIndex`, and it joins `jaiStrict` and
    # `keywordIndex` in STRICT_SETTINGS because the resolver reads the literal
    # `1` and nothing else -- the printed `1`/`0` are exactly the spellings
    # src/sources.resolve_engram_bound honours. `null` and an absent key both
    # mean the documented default (off), so a settings file that never mentions
    # it emits no line. Appended last, matching the append-last discipline of
    # the MAPPING family above -- and the position is a driver, not a style
    # choice: Python dicts preserve insertion order, so moving this entry would
    # change the observable iteration order for any consumer that iterates
    # SCHEMA.
    "engramBound": {"type": "boolean", "nullable": True},
}

# A key belongs in the environment, never in a repo-adjacent settings file.
FORBIDDEN_KEYS = {"apiKey", "apikey", "api_key", "NAN_API_KEY", "token", "secret"}

# The explicit set cannot cover the prefixed variants a per-capability setting
# invites, so the rule looks at the *shape* of the name instead of trying to
# anticipate every prefix.
#
# Refused as a credential:
#   - `apikey` squashed of case and separators, anywhere in the name: api_key,
#     api-key, apikey, embedApiKey, embedApikey, embed-apikey, apikeyPrefix,
#     NAN_EMBED_API_KEY;
#   - `token`, `secret`, `password`, `passwd` as a whole snake/kebab segment
#     (`embed_token`, `db_password`, `token`);
#   - a camelCase name whose **trailing** word is one of those singular words
#     (`embedApiKey`, `accessToken`, `dbPassword`).
#
# Deliberately NOT a credential: a name that only *carries* the word as a
# prefix or an inflection -- `maxTokens`, `tokenBudget`, `tokensPerMinute`,
# `max_tokens`, `keychainPath`, `monkey`, `tokenize`. Those fall through to the
# ordinary unknown-setting error, which is the true reason.
#
# ONE documented residual: the singular compound `maxToken` ends in `Token`
# exactly like `accessToken` does, and no shape separates a limit from a secret.
# A list of quantity prefixes (max, min, num) would be an allow-list that never
# ends (totalToken, chunkToken, ctxToken) and would still be guessing, so it is
# refused as a credential on purpose. Both READMEs say so, and
# test_singular_limit_name_is_a_documented_limitation pins it.
CREDENTIAL_WORDS = frozenset({"token", "secret", "password", "passwd"})
CREDENTIAL_TRAILING_WORDS = (
    "Key",
    "Token",
    "Secret",
    "Password",
    "Passwd",
)


def is_forbidden_key(key: str) -> bool:
    if key in FORBIDDEN_KEYS:
        return True

    # Squash case and separators first, so neither can hide a credential: one
    # check covers api_key, api-key, apikey, embedApiKey, embedApikey,
    # embed-apikey, apikeyPrefix and NAN_EMBED_API_KEY.
    if "apikey" in re.sub(r"[^a-z0-9]", "", key.lower()):
        return True

    if re.search(r"[_\-]", key) or key.islower():
        # snake_case, kebab-case or a single lowercase word: the credential word
        # must be a whole segment, never a substring, so `max_tokens`, `monkey`
        # and `tokenize` stay ordinary unknown keys.
        segments = [s for s in re.split(r"[^a-z0-9]+", key.lower()) if s]
        return any(segment in CREDENTIAL_WORDS for segment in segments)

    # camelCase / PascalCase: only the trailing word names the credential.
    return key.endswith(CREDENTIAL_TRAILING_WORDS)


def validate_url(key: str, value: str) -> None:
    """Reject anything the provider would turn into a malformed request.

    Parsed rather than pattern-matched, so `ftp://host`, a bare `host:port`,
    `http://` and a padded value are all refused at load time with a message
    that names the key, instead of failing on the first retrieval call.
    """
    if value != value.strip():
        raise ValueError(f"Setting '{key}' must be an http(s) URL, got '{value}'")

    parsed = urlparse(value)
    # A userinfo section is a credential in the settings file, which is the one
    # thing this schema refuses to hold.
    if parsed.username is not None or parsed.password is not None:
        raise ValueError(
            f"Setting '{key}' must not carry a credential. "
            "Put the key in the environment as NAN_API_KEY (or NAN_EMBED_API_KEY / "
            f"NAN_RERANK_API_KEY) instead. Expected an http(s) URL without user info, got '{value}'"
        )
    if parsed.scheme not in ("http", "https") or not parsed.netloc:
        raise ValueError(f"Setting '{key}' must be an http(s) URL, got '{value}'")


# The bridge prints one `KEY=value` line per variable, and the plugin builds the
# child environment by splitting that output on newlines. A value that spans
# lines therefore smuggles a whole variable past every name check -- including
# `NAN_API_KEY`, the one thing this file refuses to hold -- and can override a
# key (say `NAN_RERANK_DEPTH=true`) that was never validated as what it is. A
# NUL is refused one step later for the same reason: no environment holds it.
LINE_BREAKERS = ("\n", "\r", "\x00")


def validate_single_line(key: str, value: str) -> None:
    """Reject a value that would not stay inside its own output line.

    Deliberately does not echo the value, which may be the credential this file
    is not allowed to carry. `urlparse` strips line breaks before parsing, so the
    URL keys need this too: `http://host/v1\\nNAN_API_KEY=...` used to pass the
    URL validator and split the line it was printed on.
    """
    if any(character in value for character in LINE_BREAKERS):
        raise ValueError(
            f"Setting '{key}' must be a single line of text, got a value containing "
            "a line break or a NUL character. Each setting is printed as one "
            "KEY=value line and reaches the tool through the environment, so a "
            "line break would silently inject another variable."
        )


def validate_setting(key: str, value: Any) -> None:
    if is_forbidden_key(key):
        raise ValueError(
            f"Setting '{key}' is not allowed in the settings file. "
            "Put the key in the environment as NAN_API_KEY instead."
        )
    if key not in SCHEMA:
        raise ValueError(
            f"Unknown setting '{key}'. Known keys: {', '.join(sorted(SCHEMA))}"
        )
    if key not in SCHEMA:
        # If it's not in schema, we allow it but it won't be mapped to an env var
        # Unless it's reviewMode which we handle specially.
        return

    spec = SCHEMA[key]
    expected_type = spec["type"]
    
    # Nullability check
    if value is None:
        if spec.get("nullable"):
            return
        else:
            raise ValueError(f"Setting '{key}' cannot be null")

    # Type check
    if expected_type == "string":
        if not isinstance(value, str):
            raise ValueError(f"Setting '{key}' must be a string, got {type(value).__name__}")
        validate_single_line(key, value)
    if expected_type == "integer":
        # `isinstance(True, int)` is True in Python, so this has to come before
        # the plain `int` check: a JSON boolean used to pass every integer key
        # and reach the environment as `NAN_RERANK_DEPTH=true`, which the MCP
        # parses with `int()` and crashes on. Refused for every integer key, not
        # only the one a review happened to notice, and with a message that says
        # what to write instead. (`False` for a key with a `min` used to fail
        # only by accident, on the comparison, complaining about the range.)
        if isinstance(value, bool):
            raise ValueError(
                f"Setting '{key}' must be an integer, got a boolean "
                f"({json.dumps(value)}). true/false is a switch, not a number: "
                "write a whole number, e.g. 10."
            )
        if not isinstance(value, int):
            raise ValueError(f"Setting '{key}' must be an integer, got {type(value).__name__}")
    if expected_type == "boolean" and not isinstance(value, bool):
        raise ValueError(f"Setting '{key}' must be a boolean, got {type(value).__name__}")

    # Enum check
    if "enum" in spec and value not in spec["enum"]:
        raise ValueError(f"Setting '{key}' has invalid value '{value}'. Expected one of: {spec['enum']}")

    # Min check
    if "min" in spec and value < spec["min"]:
        raise ValueError(f"Setting '{key}' must be at least {spec['min']}, got {value}")

    # Format check
    if spec.get("format") == "url":
        validate_url(key, value)

# The settings whose printed text is not a plain `str(value)`: strict mode, the
# keyword-index opt-in and the Engram bound opt-in are read as the literal `1`,
# never as `true`.
STRICT_SETTINGS = frozenset({"jaiStrict", "keywordIndex", "engramBound"})


def env_value(key: str, value: Any) -> str:
    """The exact text a setting becomes in the environment.

    A boolean is `true`/`false`, the spelling every existing switch already
    prints, with documented exceptions (``STRICT_SETTINGS``): ``RHIZOMA_STRICT``
    is read as the literal ``1`` (``provider_config.resolve_strict_mode``) and
    ``RHIZOMA_KEYWORD_INDEX`` as the literal ``1`` too
    (``rhizoma_core.resolve_keyword_index``), so printing `true` for either
    would be a silent no-op -- a switch that looks set and does nothing. One
    function so the print path and `_apply_env` cannot disagree.
    """
    if key in STRICT_SETTINGS:
        return "1" if value else "0"
    return str(value).lower() if isinstance(value, bool) else str(value)


def _apply_env(settings: dict) -> None:
    """Settings are the single source of truth; env is how the modules see them."""
    for key, env_var in MAPPING.items():
        value = settings.get(key)
        if value is None:
            continue
        os.environ[env_var] = env_value(key, value)


def _call(settings: dict, tool: str, args_json: str) -> int:
    """One-shot invocation used by the native Pi tools.

    Deliberately reuses the same instrumented execution path the MCP server
    uses, so the native and MCP transports cannot drift apart.
    """
    _apply_env(settings)
    # The MCP server lives in the sibling mcp/ context directory.
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'mcp'))
    import rhizoma_mcp as mcp

    args = json.loads(args_json) if args_json else {}
    if tool == "smart_search":
        results, error = mcp.run_smart_search(
            args.get("query", ""),
            keyword_results=args.get("keyword_results"),
            top_k=args.get("top_k", 10),
            scope=args.get("scope"),
        )
        payload = {"error": error} if error is not None else results
    elif tool == "find_related":
        results, error = mcp.run_find_related(
            args["obs_id"],
            content=args.get("content"),
            corpus=args.get("corpus"),
            top_k=args.get("top_k", 5),
            scope=args.get("scope"),
        )
        payload = {"error": error} if error is not None else results
    elif tool == "build_context":
        # The one instrumented execution path both transports travel (T15):
        # max_tokens validation and scope validation happen inside it, and a
        # ValueError travels here as an error payload, like every other error.
        try:
            bundle, error = mcp.run_build_context(
                args.get("query", ""),
                args.get("max_tokens"),
                top_k=args.get("top_k", 10),
                scope=args.get("scope"),
            )
        except ValueError as e:
            payload = {"error": str(e)}
        else:
            payload = {"error": error} if error is not None else bundle
    else:
        sys.stderr.write(f"unknown tool {tool!r}; expected smart_search | find_related | build_context\n")
        return 2
    print(json.dumps(payload, ensure_ascii=False))
    return 0


def main():
    if len(sys.argv) < 2:
        sys.stderr.write(
            "Usage: settings_bridge.py <settings.json> [--call smart_search|find_related|build_context --args '<json>']\n"
        )
        sys.exit(1)

    settings_path = sys.argv[1]
    if not os.path.exists(settings_path):
        sys.stderr.write(f"Error: Settings file not found: {settings_path}\n")
        sys.exit(1)

    try:
        with open(settings_path, "r", encoding="utf-8") as f:
            settings = json.load(f)
    except Exception as e:
        sys.stderr.write(f"Error: Failed to parse JSON: {str(e)}\n")
        sys.exit(1)

    # 1. Validate all settings
    for key, value in settings.items():
        try:
            validate_setting(key, value)
        except ValueError as e:
            sys.stderr.write(f"Validation Error: {str(e)}\n")
            sys.exit(1)

    if "--call" in sys.argv:
        tool = sys.argv[sys.argv.index("--call") + 1]
        args_json = ""
        if "--args" in sys.argv:
            args_json = sys.argv[sys.argv.index("--args") + 1]
        sys.exit(_call(settings, tool, args_json))

    # 2. Generate the environment mapping
    for key, env_var in MAPPING.items():
        if key in settings:
            value = settings[key]
            if value is None:
                continue

            print(f"{env_var}={env_value(key, value)}")

if __name__ == "__main__":
    main()
