import subprocess
import json
import os
import sys
import tempfile
import unittest

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
BRIDGE = os.path.join(REPO_ROOT, "tools", "settings", "settings_bridge.py")


def run_bridge(settings_content: str) -> subprocess.CompletedProcess:
    with tempfile.NamedTemporaryFile(mode='w', suffix='.json', delete=False) as tf:
        tf.write(settings_content)
        temp_path = tf.name
    
    try:
        result = subprocess.run(
            ['python3', BRIDGE, temp_path],
            capture_output=True,
            text=True,
            cwd=REPO_ROOT,
        )
        return result
    finally:
        if os.path.exists(temp_path):
            os.remove(temp_path)


def schema():
    """The bridge's own schema, so a test covers every key it declares instead
    of a list written here that can fall behind it."""
    tools_dir = os.path.join(REPO_ROOT, "tools", "settings")
    if tools_dir not in sys.path:
        sys.path.insert(0, tools_dir)
    import settings_bridge

    return settings_bridge.SCHEMA


def keys_of_type(expected: str):
    return sorted(key for key, spec in schema().items() if spec["type"] == expected)


def split_endpoint_lines(result: subprocess.CompletedProcess):
    """The lines that configure the per-capability endpoints, excluding the
    pre-existing NAN_RERANK_DEPTH knob, which is a fusion parameter, and the
    rerank cache path, which is a cache setting that happens to share the
    NAN_RERANK_ prefix."""
    return [
        line
        for line in result.stdout.strip().split('\n')
        if line.startswith('NAN_EMBED_')
        or (
            line.startswith('NAN_RERANK_')
            and not line.startswith(('NAN_RERANK_DEPTH=', 'NAN_RERANK_CACHE_PATH='))
        )
    ]

class TestPluginSettings(unittest.TestCase):

    def test_valid_settings(self):
        settings = {
            "provider": "nan",
            "fusion": "rrf",
            "rerankDepth": 15,
            "topK": 5,
            "cachePath": "/tmp/cache.json",
            "engramDb": "~/.engram/engram.db",
            "useEngramCandidates": True,
            "timeoutSeconds": 60,
            "maxRetries": 3
        }
        result = run_bridge(json.dumps(settings))
        self.assertEqual(result.returncode, 0)
        
        # Check if all expected env vars are present
        lines = result.stdout.strip().split('\n')
        self.assertIn("NAN_PROVIDER=nan", lines)
        self.assertIn("NAN_FUSION=rrf", lines)
        self.assertIn("NAN_RERANK_DEPTH=15", lines)
        self.assertIn("NAN_TOP_K=5", lines)
        self.assertIn("NAN_CACHE_PATH=/tmp/cache.json", lines)
        self.assertIn("NAN_ENGRAM_DB=~/.engram/engram.db", lines)
        self.assertIn("NAN_USE_ENGRAM_CANDIDATES=true", lines)
        self.assertIn("NAN_TIMEOUT=60", lines)
        self.assertIn("NAN_MAX_RETRIES=3", lines)

    def test_invalid_enum(self):
        settings = {
            "fusion": "banana"
        }
        result = run_bridge(json.dumps(settings))
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("Validation Error", result.stderr)
        self.assertIn("invalid value 'banana'", result.stderr)

    def test_invalid_type(self):
        settings = {
            "topK": "not-an-int"
        }
        result = run_bridge(json.dumps(settings))
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("must be an integer", result.stderr)

    def test_defaults_on_missing_keys(self):
        # Only one key present
        settings = {
            "provider": "nan"
        }
        result = run_bridge(json.dumps(settings))
        self.assertEqual(result.returncode, 0)
        lines = result.stdout.strip().split('\n')
        self.assertEqual(len(lines), 1)
        self.assertIn("NAN_PROVIDER=nan", lines)

    def test_reviewMode_handling(self):
        # reviewMode is not an env var, so it shouldn't appear in output
        # but it should pass validation
        settings = {
            "reviewMode": True
        }
        result = run_bridge(json.dumps(settings))
        self.assertEqual(result.returncode, 0)
        self.assertNotIn("reviewMode", result.stdout)

        # But it should fail if invalid
        settings_bad = {
            "reviewMode": "not-a-bool"
        }
        result_bad = run_bridge(json.dumps(settings_bad))
        self.assertNotEqual(result_bad.returncode, 0)
        self.assertIn("must be a boolean", result_bad.stderr)

class TestSplitEndpointSettings(unittest.TestCase):
    """Settings keys that move each retrieval capability to its own endpoint.

    The plugin turns the bridge's KEY=value output into the child process
    environment, so the settings file is the supported way to install the
    per-capability split. Credentials stay out of it.
    """

    NEW_KEYS = {
        "embedBaseUrl": "http://127.0.0.1:8000/v1",
        "embedModel": "qwen3-embedding",
        "rerankBaseUrl": "http://127.0.0.1:8001/v1",
        "rerankModel": "rerank",
    }

    # What settings.example.json ships as the fresh-install preset (audit-2026-12
    # S2, owner decision: complete Jai inference integration): embeddings AND
    # rerank on the local omlx loopback server, keyless loopback, and both
    # capability models named -- the shipped embedder and the measured local
    # reranker -- so a Local-First install never mixes a local embedding
    # endpoint with a remote rerank fallback and needs no API key at all.
    # `rhiz init` still writes `rerankModel: null` (it never invents a model
    # name on a user's machine); the shipped example names the measured one
    # deliberately.
    SHIPPED_EMBED_PRESET = {
        "embedBaseUrl": "http://127.0.0.1:8082/v1",
        "embedModel": "Qwen3-Embedding-8B-4bit-DWQ",
        "embedInstruction": (
            "Given a search query, retrieve relevant passages that answer the query"
        ),
    }
    SHIPPED_RERANK_PRESET_URL = "http://127.0.0.1:8082/v1"
    SHIPPED_RERANK_PRESET_MODEL = "Qwen3-Reranker-0.6B"

    def test_each_new_key_converts_to_its_provider_variable(self):
        expected = {
            "embedBaseUrl": "NAN_EMBED_BASE_URL=http://127.0.0.1:8000/v1",
            "embedModel": "NAN_EMBED_MODEL=qwen3-embedding",
            "rerankBaseUrl": "NAN_RERANK_BASE_URL=http://127.0.0.1:8001/v1",
            "rerankModel": "NAN_RERANK_MODEL=rerank",
        }
        for key, line in expected.items():
            with self.subTest(key=key):
                result = run_bridge(json.dumps({key: self.NEW_KEYS[key]}))
                self.assertEqual(result.returncode, 0, result.stderr)
                self.assertEqual(result.stdout.strip().split('\n'), [line])

    def test_mapping_is_exactly_the_four_variables(self):
        result = run_bridge(json.dumps(self.NEW_KEYS))
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(
            sorted(split_endpoint_lines(result)),
            sorted(
                [
                    "NAN_EMBED_BASE_URL=http://127.0.0.1:8000/v1",
                    "NAN_EMBED_MODEL=qwen3-embedding",
                    "NAN_RERANK_BASE_URL=http://127.0.0.1:8001/v1",
                    "NAN_RERANK_MODEL=rerank",
                ]
            ),
        )
        # No fifth variable, and no credential variable invented: keys never
        # reach the provider from a settings file.
        self.assertEqual(len(split_endpoint_lines(result)), 4)
        self.assertNotIn("API_KEY", result.stdout)

    def test_absent_keys_emit_nothing_new(self):
        settings = {
            "provider": "nan",
            "fusion": "weighted",
            "rerankDepth": 20,
            "topK": 10,
            "maxRetries": 2,
        }
        result = run_bridge(json.dumps(settings))
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(split_endpoint_lines(result), [])
        self.assertEqual(
            result.stdout.strip().split('\n'),
            [
                "NAN_PROVIDER=nan",
                "NAN_FUSION=weighted",
                "NAN_RERANK_DEPTH=20",
                "NAN_TOP_K=10",
                "NAN_MAX_RETRIES=2",
            ],
        )

    def test_null_values_emit_nothing(self):
        # Explicit nulls emit nothing: a settings file that moves a capability
        # back to the shared fallback says so with nulls. (The shipped example
        # now pins the local omlx embedding preset instead -- see
        # test_shipped_example_settings_validates_and_emits_the_preset.)
        result = run_bridge(json.dumps({key: None for key in self.NEW_KEYS}))
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(result.stdout.strip(), "")

    def test_credential_through_a_new_key_is_refused(self):
        for key in (
            "embedApiKey",
            "embed_api_key",
            "NAN_EMBED_API_KEY",
            "rerankApiKey",
            "rerankToken",
            "apiKey",
        ):
            with self.subTest(key=key):
                result = run_bridge(json.dumps({key: "sk-not-a-real-key"}))
                self.assertNotEqual(result.returncode, 0)
                self.assertIn("Validation Error", result.stderr)
                self.assertIn("not allowed in the settings file", result.stderr)
                self.assertIn("NAN_API_KEY", result.stderr)
                self.assertEqual(result.stdout, "")

    def test_inline_credential_in_an_endpoint_url_is_refused(self):
        result = run_bridge(
            json.dumps({"embedBaseUrl": "http://user:sk-not-a-real-key@127.0.0.1:8000/v1"})
        )
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("Validation Error", result.stderr)
        self.assertIn("embedBaseUrl", result.stderr)
        self.assertIn("credential", result.stderr.lower())
        self.assertEqual(result.stdout, "")

    def test_invalid_endpoint_url_is_refused(self):
        cases = (
            ("embedBaseUrl", "ftp://127.0.0.1:8000/v1", "http(s) URL"),
            ("embedBaseUrl", "127.0.0.1:8000/v1", "http(s) URL"),
            ("embedBaseUrl", "", "http(s) URL"),
            ("rerankBaseUrl", "http://", "http(s) URL"),
            ("rerankBaseUrl", 8000, "must be a string"),
        )
        for key, value, expected in cases:
            with self.subTest(key=key, value=value):
                result = run_bridge(json.dumps({key: value}))
                self.assertNotEqual(result.returncode, 0)
                self.assertIn("Validation Error", result.stderr)
                self.assertIn(key, result.stderr)
                self.assertIn(expected, result.stderr)
                self.assertNotIn("Unknown setting", result.stderr)
                self.assertEqual(result.stdout, "")

    # The complete stdout the shipped example must emit, pinned as an ordered
    # list: the embedding persistence path (U2) is explicit in the preset, so
    # `cachePath` prints its `NAN_CACHE_PATH` line between `NAN_TOP_K` and
    # `NAN_ENGRAM_DB`; the audit-2026-12 S2 rerank alignment prints its
    # `NAN_RERANK_BASE_URL` line after the embed keys, and the owner decision to
    # complete the Jai inference integration prints the measured local reranker
    # as `NAN_RERANK_MODEL` right after it; the S2 guard the preset sets prints
    # its `RHIZOMA_LOCAL_ONLY=true` line after that --
    # exactly where the bridge's MAPPING puts them (localOnly sits with the
    # RHIZOMA_* tail, after the endpoint family). A key added or removed from
    # the example, or reordered, fails here. The Engram bound opt-in
    # (s6-backlog T4) ships `null` in the example and emits nothing, so this
    # list is unchanged by it; a non-null value would add a
    # `RHIZOMA_ENGRAM_BOUND` line and fail here.
    SHIPPED_EXAMPLE_STDOUT = [
        "NAN_PROVIDER=auto",
        "NAN_FUSION=weighted",
        "NAN_RERANK_DEPTH=20",
        "NAN_TOP_K=10",
        "NAN_CACHE_PATH=~/.engram/smart-retrieval/embeddings.json",
        "NAN_ENGRAM_DB=~/.engram/engram.db",
        "NAN_USE_ENGRAM_CANDIDATES=true",
        "NAN_TIMEOUT=30",
        "NAN_MAX_RETRIES=2",
        "NAN_EMBED_BASE_URL=http://127.0.0.1:8082/v1",
        "NAN_EMBED_MODEL=Qwen3-Embedding-8B-4bit-DWQ",
        "NAN_EMBED_INSTRUCTION=Given a search query, retrieve relevant passages that answer the query",
        "NAN_RERANK_BASE_URL=http://127.0.0.1:8082/v1",
        "NAN_RERANK_MODEL=Qwen3-Reranker-0.6B",
        "RHIZOMA_LOCAL_ONLY=true",
    ]

    def test_shipped_example_settings_validates_and_emits_the_local_omlx_preset(self):
        # The fresh-install preset points embeddings AND rerank at the local
        # loopback server (audit-2026-12 S2: the preset must not mix a local
        # embedding endpoint with a remote rerank fallback), persists the
        # embedding cache explicitly, and no credential can ship in the file.
        example = os.path.join(REPO_ROOT, "pi", "rhizoma", "settings.example.json")
        result = subprocess.run(
            ['python3', 'tools/settings/settings_bridge.py', example],
            capture_output=True,
            text=True,
            cwd=REPO_ROOT,
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(result.stdout.strip().split('\n'), self.SHIPPED_EXAMPLE_STDOUT)
        self.assertEqual(
            sorted(split_endpoint_lines(result)),
            sorted(
                [
                    f"NAN_EMBED_BASE_URL={self.SHIPPED_EMBED_PRESET['embedBaseUrl']}",
                    f"NAN_EMBED_MODEL={self.SHIPPED_EMBED_PRESET['embedModel']}",
                    f"NAN_EMBED_INSTRUCTION={self.SHIPPED_EMBED_PRESET['embedInstruction']}",
                    f"NAN_RERANK_BASE_URL={self.SHIPPED_RERANK_PRESET_URL}",
                    f"NAN_RERANK_MODEL={self.SHIPPED_RERANK_PRESET_MODEL}",
                ]
            ),
        )
        # Rerank ships on the same loopback server with the measured local
        # reranker named: exactly the rerank endpoint and model lines, and no
        # credential line anywhere (keys live in the environment, never here).
        self.assertEqual(
            [line for line in split_endpoint_lines(result) if line.startswith("NAN_RERANK_")],
            [
                f"NAN_RERANK_BASE_URL={self.SHIPPED_RERANK_PRESET_URL}",
                f"NAN_RERANK_MODEL={self.SHIPPED_RERANK_PRESET_MODEL}",
            ],
        )
        self.assertNotIn("API_KEY", result.stdout)
        with open(example, "r", encoding="utf-8") as f:
            shipped = json.load(f)
        for key, value in self.SHIPPED_EMBED_PRESET.items():
            self.assertEqual(shipped[key], value)
        # The embedding cache path ships explicit: the same default the MCP
        # resolver uses, so persistence is a visible part of the preset and not
        # an implicit module default (U2).
        self.assertEqual(
            shipped["cachePath"], "~/.engram/smart-retrieval/embeddings.json"
        )
        self.assertEqual(shipped["rerankBaseUrl"], self.SHIPPED_RERANK_PRESET_URL)
        # The shipped example names both capability models of the complete Jai
        # inference integration: the embedder and the measured local reranker
        # (keyless loopback -- no credential in the file).
        self.assertIn("rerankModel", shipped)
        self.assertEqual(
            shipped["rerankModel"], self.SHIPPED_RERANK_PRESET_MODEL
        )
        # The Local-First guard ships on (audit-2026-12 S2): the preset sets
        # `localOnly: true`, the bridge emits it in its own MAPPING position,
        # and the emitted text is exactly the spelling the resolver honours.
        self.assertIs(shipped["localOnly"], True)
        self.assertIn("RHIZOMA_LOCAL_ONLY=true", result.stdout.split('\n'))


class TestRerankCachePathSetting(unittest.TestCase):
    """The rerank score cache must be reachable from a settings file.

    ``NAN_RERANK_CACHE_PATH`` was environment-only, so a plugin user could move
    the embedding cache (``cachePath``) but not the rerank cache that defaults
    to that same directory. It follows ``cachePath``'s conventions: nullable,
    ``null`` emits nothing, and the value is a path -- so it is never put
    through the URL validator, and a path is not a secret, so the credential
    refusal must not react to the name.
    """

    def test_setting_converts_to_its_variable(self):
        result = run_bridge(json.dumps({"rerankCachePath": "/tmp/scores.json"}))
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(
            result.stdout.strip().split('\n'),
            ["NAN_RERANK_CACHE_PATH=/tmp/scores.json"],
        )

    def test_absent_key_emits_nothing(self):
        settings = {
            "provider": "nan",
            "cachePath": "/tmp/cache.json",
            "rerankDepth": 20,
        }
        result = run_bridge(json.dumps(settings))
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(
            result.stdout.strip().split('\n'),
            [
                "NAN_PROVIDER=nan",
                "NAN_RERANK_DEPTH=20",
                "NAN_CACHE_PATH=/tmp/cache.json",
            ],
        )
        self.assertNotIn("NAN_RERANK_CACHE_PATH", result.stdout)

    def test_null_emits_nothing(self):
        result = run_bridge(json.dumps({"rerankCachePath": None}))
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(result.stdout.strip(), "")

    def test_a_path_is_not_put_through_the_url_validator(self):
        # Neither a home-relative path nor a value that would never parse as an
        # http(s) URL is refused: this is a filesystem path, not an endpoint.
        for value in ("~/.engram/smart-retrieval/scores.json", "relative/scores.json", "-", "off"):
            with self.subTest(value=value):
                result = run_bridge(json.dumps({"rerankCachePath": value}))
                self.assertEqual(result.returncode, 0, result.stderr)
                self.assertEqual(
                    result.stdout.strip().split('\n'), [f"NAN_RERANK_CACHE_PATH={value}"]
                )

    def test_key_is_not_treated_as_a_credential(self):
        sys.path.insert(0, os.path.join(REPO_ROOT, "tools", "settings"))
        import settings_bridge

        self.assertIn("rerankCachePath", settings_bridge.SCHEMA)
        self.assertFalse(settings_bridge.is_forbidden_key("rerankCachePath"))
        self.assertEqual(
            settings_bridge.MAPPING["rerankCachePath"], "NAN_RERANK_CACHE_PATH"
        )

    def test_invalid_type_is_refused(self):
        result = run_bridge(json.dumps({"rerankCachePath": 42}))
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("must be a string", result.stderr)

    def test_shipped_example_ships_it_as_null(self):
        example = os.path.join(REPO_ROOT, "pi", "rhizoma", "settings.example.json")
        with open(example, "r", encoding="utf-8") as f:
            shipped = json.load(f)
        self.assertIn("rerankCachePath", shipped)
        self.assertIsNone(shipped["rerankCachePath"])
        result = subprocess.run(
            ['python3', 'tools/settings/settings_bridge.py', example],
            capture_output=True,
            text=True,
            cwd=REPO_ROOT,
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertNotIn("NAN_RERANK_CACHE_PATH", result.stdout)


class TestEmbedInstructionSetting(unittest.TestCase):
    """The query-side embedding instruction must be installable from a settings
    file, because a human who can move `embedModel` cannot otherwise adopt the
    instruction that made that model win the measured comparison.

    It is free text -- an instruction, not a path and not an endpoint -- so it is
    never put through the URL validator, and it carries no credential word.
    """

    INSTRUCTION = (
        "Given a web search query, retrieve relevant passages that answer the query"
    )

    def test_setting_converts_to_its_variable(self):
        result = run_bridge(json.dumps({"embedInstruction": self.INSTRUCTION}))
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(
            result.stdout.strip().split('\n'),
            [f"NAN_EMBED_INSTRUCTION={self.INSTRUCTION}"],
        )

    def test_null_emits_nothing(self):
        result = run_bridge(json.dumps({"embedInstruction": None}))
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(result.stdout.strip(), "")

    def test_free_text_is_not_put_through_the_url_validator(self):
        # An instruction is a sentence: it may contain spaces, punctuation, or
        # text no URL parser accepts. None of that is an error.
        for value in ("retrieve: the relevant passage", "ftp://not/a-url", "a=b c?d"):
            with self.subTest(value=value):
                result = run_bridge(json.dumps({"embedInstruction": value}))
                self.assertEqual(result.returncode, 0, result.stderr)
                self.assertEqual(
                    result.stdout.strip().split('\n'),
                    [f"NAN_EMBED_INSTRUCTION={value}"],
                )

    def test_invalid_type_is_refused(self):
        result = run_bridge(json.dumps({"embedInstruction": 42}))
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("must be a string", result.stderr)

    def test_key_is_not_treated_as_a_credential(self):
        sys.path.insert(0, os.path.join(REPO_ROOT, "tools", "settings"))
        import settings_bridge

        self.assertIn("embedInstruction", settings_bridge.SCHEMA)
        self.assertFalse(settings_bridge.is_forbidden_key("embedInstruction"))
        self.assertEqual(
            settings_bridge.MAPPING["embedInstruction"], "NAN_EMBED_INSTRUCTION"
        )

    def test_shipped_example_ships_the_instruction_and_emits_it(self):
        # The fresh-install embedding preset carries the query-side task
        # instruction that made the shipped model win the measured comparison.
        example = os.path.join(REPO_ROOT, "pi", "rhizoma", "settings.example.json")
        with open(example, "r", encoding="utf-8") as f:
            shipped = json.load(f)
        self.assertIn("embedInstruction", shipped)
        self.assertEqual(
            shipped["embedInstruction"],
            "Given a search query, retrieve relevant passages that answer the query",
        )
        result = subprocess.run(
            ['python3', 'tools/settings/settings_bridge.py', example],
            capture_output=True,
            text=True,
            cwd=REPO_ROOT,
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn(
            f"NAN_EMBED_INSTRUCTION={shipped['embedInstruction']}",
            result.stdout.split('\n'),
        )


class TestEmbedMaxCharsSetting(unittest.TestCase):
    """The pre-embedding text cap must be installable from a settings file.

    ``NAN_EMBED_MAX_CHARS`` is a measurement knob, off unless configured
    (odd/tasks/rerank-cache-and-embed-variants.md, S4). The provider parses it as
    "a positive integer enables the cap; unset, blank, ``0``, a negative value
    or non-numeric text all mean off" (``src/providers.py``,
    ``resolve_embed_max_chars``), so the schema must accept ``0`` and negatives
    instead of refusing them as out of range, and the value is an integer --
    never a path, never an endpoint.
    """

    def test_setting_converts_to_its_variable(self):
        result = run_bridge(json.dumps({"embedMaxChars": 512}))
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(
            result.stdout.strip().split('\n'),
            ["NAN_EMBED_MAX_CHARS=512"],
        )

    def test_null_emits_nothing(self):
        result = run_bridge(json.dumps({"embedMaxChars": None}))
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(result.stdout.strip(), "")

    def test_absent_key_emits_nothing(self):
        settings = {"provider": "nan", "embedModel": "qwen3-embedding"}
        result = run_bridge(json.dumps(settings))
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(
            result.stdout.strip().split('\n'),
            ["NAN_PROVIDER=nan", "NAN_EMBED_MODEL=qwen3-embedding"],
        )
        self.assertNotIn("NAN_EMBED_MAX_CHARS", result.stdout)

    def test_zero_is_accepted_and_means_off(self):
        # `0` is meaningful -- the provider reads it as "cap off" -- so it must
        # not be refused as falsy or as an out-of-range minimum.
        result = run_bridge(json.dumps({"embedMaxChars": 0}))
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(
            result.stdout.strip().split('\n'),
            ["NAN_EMBED_MAX_CHARS=0"],
        )

    def test_negative_is_accepted_because_the_provider_reads_it_as_off(self):
        # `resolve_embed_max_chars` returns 0 for any non-positive integer, so a
        # negative value is a legal statement of "off", not a mistake to reject.
        for value in (-1, -4096):
            with self.subTest(value=value):
                result = run_bridge(json.dumps({"embedMaxChars": value}))
                self.assertEqual(result.returncode, 0, result.stderr)
                self.assertEqual(
                    result.stdout.strip().split('\n'),
                    [f"NAN_EMBED_MAX_CHARS={value}"],
                )

    def test_non_integer_is_refused(self):
        # A quoted number and a fractional one are not integers: a settings file
        # that says "512" or 12.5 is a mistake worth an error, not a value
        # silently coerced into the environment.
        for value in ("512", 12.5, ""):
            with self.subTest(value=value):
                result = run_bridge(json.dumps({"embedMaxChars": value}))
                self.assertNotEqual(result.returncode, 0)
                self.assertIn("Validation Error", result.stderr)
                self.assertIn("embedMaxChars", result.stderr)
                self.assertIn("must be an integer", result.stderr)
                self.assertNotIn("not allowed in the settings file", result.stderr)
                self.assertEqual(result.stdout, "")

    def test_key_is_not_treated_as_a_credential(self):
        sys.path.insert(0, os.path.join(REPO_ROOT, "tools", "settings"))
        import settings_bridge

        self.assertIn("embedMaxChars", settings_bridge.SCHEMA)
        self.assertFalse(settings_bridge.is_forbidden_key("embedMaxChars"))
        self.assertEqual(
            settings_bridge.MAPPING["embedMaxChars"], "NAN_EMBED_MAX_CHARS"
        )

    def test_shipped_example_ships_it_as_null_and_emits_nothing_new(self):
        example = os.path.join(REPO_ROOT, "pi", "rhizoma", "settings.example.json")
        with open(example, "r", encoding="utf-8") as f:
            shipped = json.load(f)
        self.assertIn("embedMaxChars", shipped)
        self.assertIsNone(shipped["embedMaxChars"])
        result = subprocess.run(
            ['python3', 'tools/settings/settings_bridge.py', example],
            capture_output=True,
            text=True,
            cwd=REPO_ROOT,
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertNotIn("NAN_EMBED_MAX_CHARS", result.stdout)


class TestToolSwitches(unittest.TestCase):
    """Per-tool switches: each tool can be loaded or not (T2, S1/S2/S5).

    The two keys decide *which* tools the capability publishes, so they are
    booleans that default to on: absent or ``null`` emits nothing, which is what
    keeps an untouched install loading exactly the two tools it loaded before.
    """

    SWITCHES = {
        "enableSmartSearch": "RHIZOMA_ENABLE_SMART_SEARCH",
        "enableFindRelated": "RHIZOMA_ENABLE_FIND_RELATED",
    }

    def test_each_switch_converts_to_its_variable(self):
        for key, expected in (
            ("enableSmartSearch", "RHIZOMA_ENABLE_SMART_SEARCH=false"),
            ("enableFindRelated", "RHIZOMA_ENABLE_FIND_RELATED=false"),
        ):
            with self.subTest(key=key):
                result = run_bridge(json.dumps({key: False}))
                self.assertEqual(result.returncode, 0, result.stderr)
                self.assertEqual(result.stdout.strip().split('\n'), [expected])

    def test_true_is_printed_the_way_every_other_switch_prints(self):
        result = run_bridge(json.dumps({"enableSmartSearch": True}))
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(
            result.stdout.strip().split('\n'), ["RHIZOMA_ENABLE_SMART_SEARCH=true"]
        )

    def test_absent_and_null_emit_nothing(self):
        for settings in ({}, {key: None for key in self.SWITCHES}):
            with self.subTest(settings=settings):
                result = run_bridge(json.dumps(settings))
                self.assertEqual(result.returncode, 0, result.stderr)
                self.assertEqual(result.stdout.strip(), "")

    def test_a_non_boolean_is_refused(self):
        for value in ("false", 0, 1, [], {}):
            with self.subTest(value=json.dumps(value)):
                result = run_bridge(json.dumps({"enableSmartSearch": value}))
                self.assertNotEqual(result.returncode, 0)
                self.assertIn("Validation Error", result.stderr)
                self.assertIn("enableSmartSearch", result.stderr)
                self.assertIn("must be a boolean", result.stderr)
                self.assertEqual(result.stdout, "")

    def test_the_switches_are_not_credentials(self):
        sys.path.insert(0, os.path.join(REPO_ROOT, "tools", "settings"))
        import settings_bridge

        for key in self.SWITCHES:
            with self.subTest(key=key):
                self.assertIn(key, settings_bridge.SCHEMA)
                self.assertFalse(settings_bridge.is_forbidden_key(key))


class TestContextModeSetting(unittest.TestCase):
    """The retrieval mode: read-only alongside gentle Engram, or full.

    `RHIZOMA_MODE` is the one setting that decides whether the module may write
    at all, so it has exactly two accepted values and no third. The settings key
    is `rhizomaMode` (the rebrand head, rhizoma-rebrand T2) with the pre-rename
    `jaiContextMode` kept as the legacy fallback (S4): both keys print the same
    variable, so an existing settings file keeps working whether or not it was
    migrated. Absent or `null` emits nothing, which is what keeps an untouched
    install in `read` mode -- today's behaviour -- and the bridge's output
    byte-identical.
    """

    KEYS = {
        "rhizomaMode": "RHIZOMA_MODE",
        "jaiContextMode": "RHIZOMA_MODE",  # legacy fallback (S4)
    }

    def test_each_key_converts_its_mode_to_the_variable(self):
        for key in self.KEYS:
            for mode in ("read", "full"):
                with self.subTest(key=key, mode=mode):
                    result = run_bridge(json.dumps({key: mode}))
                    self.assertEqual(result.returncode, 0, result.stderr)
                    self.assertEqual(
                        result.stdout.strip().split('\n'),
                        [f"{self.KEYS[key]}={mode}"],
                    )

    def test_absent_and_null_emit_nothing(self):
        for settings in ({}, {key: None for key in self.KEYS}):
            with self.subTest(settings=settings):
                result = run_bridge(json.dumps(settings))
                self.assertEqual(result.returncode, 0, result.stderr)
                self.assertEqual(result.stdout.strip(), "")

    def test_a_third_mode_is_refused_by_name(self):
        # A value the module would raise on must not reach the environment:
        # the bridge names the setting here, at load time, for both keys.
        for key in self.KEYS:
            with self.subTest(key=key):
                result = run_bridge(json.dumps({key: "write"}))
                self.assertNotEqual(result.returncode, 0)
                self.assertIn("Validation Error", result.stderr)
                self.assertIn("invalid value 'write'", result.stderr)
                self.assertIn(key, result.stderr)
                self.assertIn("read", result.stderr)
                self.assertIn("full", result.stderr)
                self.assertEqual(result.stdout, "")

    def test_a_non_string_is_refused(self):
        for key in self.KEYS:
            for value in (True, 1, ["read"]):
                with self.subTest(key=key, value=json.dumps(value)):
                    result = run_bridge(json.dumps({key: value}))
                    self.assertNotEqual(result.returncode, 0)
                    self.assertIn("Validation Error", result.stderr)
                    self.assertIn(key, result.stderr)
                    self.assertEqual(result.stdout, "")

    def test_both_keys_map_to_the_variable_and_are_not_credentials(self):
        sys.path.insert(0, os.path.join(REPO_ROOT, "tools", "settings"))
        import settings_bridge

        for key, variable in self.KEYS.items():
            with self.subTest(key=key):
                self.assertEqual(settings_bridge.MAPPING[key], variable)
                self.assertFalse(settings_bridge.is_forbidden_key(key))
        # The legacy key keeps its pinned position -- fifth from last, the
        # keyword-index opt-in (P3b) appended after the two write paths and the
        # Engram bound opt-in (s6-backlog T1) appended after that -- so the
        # line-order guards of older installs do not move. The rebrand key sits
        # immediately before it.
        mapping = list(settings_bridge.MAPPING)
        self.assertEqual(mapping[-5], "jaiContextMode")
        self.assertEqual(mapping[mapping.index("jaiContextMode") - 1], "rhizomaMode")

    def test_shipped_example_ships_both_keys_as_null_and_emits_nothing_new(self):
        # "Both keys" are this class's two retrieval-mode keys (rhizomaMode
        # and its legacy fallback jaiContextMode), not every nullable knob the
        # example carries: the Engram bound opt-in (s6-backlog T4) is a
        # different knob, pinned as null in the example by the ordered-stdout
        # pin above (a non-null value would emit a RHIZOMA_ENGRAM_BOUND line
        # and fail there) and by EXAMPLE_KEY_ORDER in tests/test_jai_cli.py.
        example = os.path.join(REPO_ROOT, "pi", "rhizoma", "settings.example.json")
        with open(example, "r", encoding="utf-8") as f:
            shipped = json.load(f)
        for key in self.KEYS:
            self.assertIn(key, shipped)
            self.assertIsNone(shipped[key])
        result = subprocess.run(
            ['python3', 'tools/settings/settings_bridge.py', example],
            capture_output=True,
            text=True,
            cwd=REPO_ROOT,
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertNotIn("RHIZOMA_MODE", result.stdout)


class TestContextPathSettings(unittest.TestCase):
    """The two files full mode owns, as settings keys.

    The write locations shipped as environment-only names
    (`RHIZOMA_WIKI_PATH` / `RHIZOMA_SIDECAR_PATH`, legacy `JAI_CTX_*` chain),
    which meant a settings-file user could switch the module to `full` and
    could not move the write. Both mode keys sit before them in the mapping,
    so a file that never mentions them keeps emitting exactly the lines it
    emitted before, and `null` (what the shipped example holds) emits nothing
    at all.
    """

    KEYS = {
        "jaiWikiPath": "RHIZOMA_WIKI_PATH",
        "jaiSidecarPath": "RHIZOMA_SIDECAR_PATH",
    }

    def test_each_path_converts_to_its_variable(self):
        for key, variable in self.KEYS.items():
            with self.subTest(key=key):
                result = run_bridge(json.dumps({key: "/tmp/jai/wiki.json"}))
                self.assertEqual(result.returncode, 0, result.stderr)
                self.assertEqual(
                    result.stdout.strip().split('\n'),
                    [f"{variable}=/tmp/jai/wiki.json"],
                )

    def test_a_tilde_path_is_passed_through_untouched(self):
        # The module expands `~` (`rhizoma.resolve_wiki_path`); a
        # bridge that expanded it would put the writer's `$HOME` in the file.
        result = run_bridge(json.dumps({"jaiSidecarPath": "~/notes/provenance.json"}))
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(
            result.stdout.strip(), "RHIZOMA_SIDECAR_PATH=~/notes/provenance.json"
        )

    def test_the_disable_value_and_a_relative_path_are_legal(self):
        for value in ("-", "off", "notes/wiki.json"):
            with self.subTest(value=value):
                result = run_bridge(json.dumps({"jaiWikiPath": value}))
                self.assertEqual(result.returncode, 0, result.stderr)
                self.assertEqual(result.stdout.strip(), f"RHIZOMA_WIKI_PATH={value}")

    def test_absent_and_null_emit_nothing(self):
        for settings in ({}, {key: None for key in self.KEYS}):
            with self.subTest(settings=settings):
                result = run_bridge(json.dumps(settings))
                self.assertEqual(result.returncode, 0, result.stderr)
                self.assertEqual(result.stdout.strip(), "")

    def test_a_non_string_is_refused(self):
        for value in (True, 1, ["/tmp/wiki.json"]):
            with self.subTest(value=json.dumps(value)):
                result = run_bridge(json.dumps({"jaiWikiPath": value}))
                self.assertNotEqual(result.returncode, 0)
                self.assertIn("Validation Error", result.stderr)
                self.assertIn("jaiWikiPath", result.stderr)
                self.assertEqual(result.stdout, "")

    def test_the_keys_are_mapped_in_order_and_are_not_credentials(self):
        sys.path.insert(0, os.path.join(REPO_ROOT, "tools", "settings"))
        import settings_bridge

        for key, variable in self.KEYS.items():
            with self.subTest(key=key):
                self.assertEqual(settings_bridge.MAPPING[key], variable)
                self.assertFalse(settings_bridge.is_forbidden_key(key))
                self.assertEqual(
                    settings_bridge.SCHEMA[key], {"type": "string", "nullable": True}
                )
        # The two write locations stay the last two of the older families (the
        # keyword-index opt-in is appended after them, then the Engram bound
        # opt-in last of all), and both mode keys sit before them: the line
        # order of a settings file that never mentions the new keys cannot
        # move.
        mapping = list(settings_bridge.MAPPING)
        self.assertEqual(
            mapping[-4:],
            ["jaiWikiPath", "jaiSidecarPath", "keywordIndex", "engramBound"],
        )
        self.assertLess(mapping.index("rhizomaMode"), mapping.index("jaiWikiPath"))
        self.assertLess(mapping.index("jaiContextMode"), mapping.index("jaiWikiPath"))

    def test_shipped_example_ships_them_as_null_and_emits_nothing_new(self):
        example = os.path.join(REPO_ROOT, "pi", "rhizoma", "settings.example.json")
        with open(example, "r", encoding="utf-8") as f:
            shipped = json.load(f)
        self.assertEqual(list(shipped)[-2:], list(self.KEYS))
        for key in self.KEYS:
            self.assertIsNone(shipped[key])
        result = subprocess.run(
            ['python3', 'tools/settings/settings_bridge.py', example],
            capture_output=True,
            text=True,
            cwd=REPO_ROOT,
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        for variable in self.KEYS.values():
            self.assertNotIn(variable, result.stdout)


class TestCapabilitySwitchSettings(unittest.TestCase):
    """The two capability switches the resolver declares (audit-2026-12 S3).

    ``src/capabilities.py`` resolves ``modelPlacement`` and ``outputGuardrail``
    on the heads ``RHIZOMA_MODEL_PLACEMENT`` / ``RHIZOMA_OUTPUT_GUARDRAIL``,
    but the bridge refused both keys as unknown settings, so a settings file
    carrying them failed bridge validation -- the caveat the Pi README
    documented until this mapping landed. Same nullable-boolean shape as
    ``candidateExpansion``: absent or ``null`` emits nothing (the resolver's
    documented default, off), and the printed ``true``/``false`` are exactly
    the spellings the resolver accepts.
    """

    KEYS = {
        "modelPlacement": "RHIZOMA_MODEL_PLACEMENT",
        "outputGuardrail": "RHIZOMA_OUTPUT_GUARDRAIL",
    }

    def test_each_key_converts_to_its_variable(self):
        for key, variable in self.KEYS.items():
            for value in (True, False):
                with self.subTest(key=key, value=value):
                    result = run_bridge(json.dumps({key: value}))
                    self.assertEqual(result.returncode, 0, result.stderr)
                    self.assertEqual(
                        result.stdout.strip().split('\n'),
                        [f"{variable}={'true' if value else 'false'}"],
                    )

    def test_absent_and_null_emit_nothing(self):
        for settings in ({}, {key: None for key in self.KEYS}):
            with self.subTest(settings=settings):
                result = run_bridge(json.dumps(settings))
                self.assertEqual(result.returncode, 0, result.stderr)
                self.assertEqual(result.stdout.strip(), "")

    def test_a_non_boolean_is_refused(self):
        for key in self.KEYS:
            for value in ("yes", "on", 1, 0, []):
                with self.subTest(key=key, value=json.dumps(value)):
                    result = run_bridge(json.dumps({key: value}))
                    self.assertNotEqual(result.returncode, 0)
                    self.assertIn("Validation Error", result.stderr)
                    self.assertIn(key, result.stderr)
                    self.assertIn("must be a boolean", result.stderr)
                    self.assertEqual(result.stdout, "")

    def test_the_keys_are_mapped_nullable_booleans_and_not_credentials(self):
        sys.path.insert(0, os.path.join(REPO_ROOT, "tools", "settings"))
        import settings_bridge

        for key, variable in self.KEYS.items():
            with self.subTest(key=key):
                self.assertEqual(settings_bridge.MAPPING[key], variable)
                self.assertEqual(
                    settings_bridge.SCHEMA[key], {"type": "boolean", "nullable": True}
                )
                self.assertFalse(settings_bridge.is_forbidden_key(key))

    def test_the_mapping_matches_the_resolver_declaration(self):
        """One source of truth: the bridge maps the exact env head and settings
        key ``src/capabilities.py`` declares for both switches."""
        sys.path.insert(0, os.path.join(REPO_ROOT, "tools", "settings"))
        sys.path.insert(0, os.path.join(REPO_ROOT, "src"))
        import capabilities
        import settings_bridge

        self.assertEqual(
            settings_bridge.MAPPING["modelPlacement"],
            capabilities.MODEL_PLACEMENT_ENV_CHAIN[0],
        )
        self.assertEqual(
            settings_bridge.MAPPING["outputGuardrail"],
            capabilities.OUTPUT_GUARDRAIL_ENV_CHAIN[0],
        )
        self.assertEqual(capabilities.MODEL_PLACEMENT_SETTINGS_KEY, "modelPlacement")
        self.assertEqual(
            capabilities.OUTPUT_GUARDRAIL_SETTINGS_KEY, "outputGuardrail"
        )

    def test_the_emitted_booleans_round_trip_into_the_resolver(self):
        """The bridge's text is the resolver's input: the printed ``true`` /
        ``false`` are the spellings ``resolve_model_placement`` and
        ``resolve_output_guardrail`` accept on their env head."""
        sys.path.insert(0, os.path.join(REPO_ROOT, "src"))
        import capabilities

        for key, variable, resolver in (
            ("modelPlacement", "RHIZOMA_MODEL_PLACEMENT", capabilities.resolve_model_placement),
            ("outputGuardrail", "RHIZOMA_OUTPUT_GUARDRAIL", capabilities.resolve_output_guardrail),
        ):
            for value in (True, False):
                with self.subTest(key=key, value=value):
                    result = run_bridge(json.dumps({key: value}))
                    self.assertEqual(result.returncode, 0, result.stderr)
                    emitted = result.stdout.strip().partition("=")[2]
                    enabled, source, source_path = resolver(
                        env={variable: emitted}
                    )
                    self.assertIs(enabled, value)
                    self.assertEqual(source, "env")
                    self.assertEqual(source_path, variable)

    def test_an_unmapped_key_is_still_rejected(self):
        # PRESERVE: adding these two mappings does not open the schema -- a key
        # that is not declared still fails bridge validation by name.
        result = run_bridge(json.dumps({"modelPlacementExtra": True}))
        self.assertEqual(result.returncode, 1)
        self.assertIn("Unknown setting", result.stderr)
        self.assertIn("modelPlacementExtra", result.stderr)
        self.assertEqual(result.stdout, "")


class TestCredentialKeyShapes(unittest.TestCase):
    """The settings file refuses a *credential-shaped name*, not every name that
    happens to contain the word.

    A false credential message is worse than an unknown-key message: it states a
    reason that is not true and hides the real one (the key does not exist), and
    it would permanently block any future legitimate limit whose name carries the
    word `token`.
    """

    CREDENTIAL_SHAPED = (
        # exact and snake/kebab segment matches
        "apiKey",
        "apikey",
        "api_key",
        "api-key",
        "NAN_API_KEY",
        "token",
        "secret",
        "password",
        "passwd",
        "NAN_EMBED_API_KEY",
        "embed_api_key",
        "embed-api-key",
        "embed_token",
        "rerank_token",
        "db_password",
        # camelCase whose trailing word is the credential word
        "embedApiKey",
        "rerankApiKey",
        "embedAccessKey",
        "accessToken",
        "rerankToken",
        "embedSecret",
        "dbPassword",
        # `apikey` squashed of case and separators, anywhere in the name: a
        # prefix or a suffix around the word cannot hide it from the detector.
        "embed-apikey",
        "embed_apikey",
        "embedApikey",
        "rerank-apikey",
        "X-apikey",
        "apikeyPrefix",
    )

    # A limit, not a secret: the credential word is a prefix or an inflection.
    NON_CREDENTIAL = (
        "maxTokens",
        "tokenBudget",
        "tokensPerMinute",
        "max_tokens",
        "tokensPerChunk",
        "tokenBudgetMs",
        "keychainPath",
        "monkey",
        "tokenize",
    )

    def test_credential_shaped_names_are_refused_as_credentials(self):
        for key in self.CREDENTIAL_SHAPED:
            with self.subTest(key=key):
                result = run_bridge(json.dumps({key: "sk-not-a-real-key"}))
                self.assertEqual(result.returncode, 1)
                self.assertIn("Validation Error", result.stderr)
                self.assertIn("not allowed in the settings file", result.stderr)
                self.assertIn("NAN_API_KEY", result.stderr)
                self.assertNotIn("Unknown setting", result.stderr)
                self.assertEqual(result.stdout, "")

    def test_non_credential_token_names_get_the_unknown_setting_error(self):
        for key in self.NON_CREDENTIAL:
            with self.subTest(key=key):
                result = run_bridge(json.dumps({key: 512}))
                # Still refused — the key does not exist — but for the true reason.
                self.assertEqual(result.returncode, 1)
                self.assertIn("Validation Error", result.stderr)
                self.assertIn("Unknown setting", result.stderr)
                self.assertIn(key, result.stderr)
                self.assertNotIn("not allowed in the settings file", result.stderr)
                self.assertEqual(result.stdout, "")

    def test_singular_limit_name_is_a_documented_limitation(self):
        """Deliberate, not accidental: the rule reads shape, not meaning.

        `maxToken` ends in `Token` exactly like `accessToken` does, and no shape
        separates a limit from a secret. A list of quantity prefixes (max, min,
        num) would be an allow-list that never ends -- totalToken, chunkToken,
        ctxToken -- and would still be guessing. So the singular compound is
        refused as a credential and both READMEs state the residual; the
        prefixed and inflected forms in NON_CREDENTIAL stay unknown keys.
        """
        result = run_bridge(json.dumps({"maxToken": 512}))
        self.assertEqual(result.returncode, 1)
        self.assertIn("Validation Error", result.stderr)
        self.assertIn("not allowed in the settings file", result.stderr)
        self.assertNotIn("Unknown setting", result.stderr)
        self.assertEqual(result.stdout, "")

    def test_every_key_in_the_schema_passes_credential_detection(self):
        # The narrowing must not reject a supported key: the schema is the set of
        # names the detector may never flag.
        sys.path.insert(0, os.path.join(REPO_ROOT, "tools", "settings"))
        import settings_bridge

        for key in settings_bridge.SCHEMA:
            with self.subTest(key=key):
                self.assertFalse(settings_bridge.is_forbidden_key(key))


class TestBooleanIsNotAnInteger(unittest.TestCase):
    """`isinstance(True, int)` is `True` in Python, so a JSON boolean used to
    pass every integer key. The bridge then printed `NAN_RERANK_DEPTH=true`, and
    `tools/mcp/jai_context_retrieval_mcp.py` parses that line with
    `int(os.environ.get("NAN_RERANK_DEPTH", "20"))`, which raises. A settings
    file the user was told was valid therefore crashed the tool on its first
    call instead of being refused at load time.

    The refusal belongs to the schema, not to one key: every integer key refuses
    a boolean, with a message that says what to write instead.
    """

    BOOLEANS = (True, False)

    def test_every_integer_key_refuses_a_json_boolean(self):
        integer_keys = keys_of_type("integer")
        # Guard the guard: an empty or stale sweep would pass silently.
        self.assertIn("rerankDepth", integer_keys)
        self.assertIn("embedMaxChars", integer_keys)
        for key in integer_keys:
            for value in self.BOOLEANS:
                with self.subTest(key=key, value=json.dumps(value)):
                    result = run_bridge(json.dumps({key: value}))
                    self.assertEqual(result.returncode, 1, result.stdout)
                    self.assertIn("Validation Error", result.stderr)
                    self.assertIn(key, result.stderr)
                    self.assertIn("must be an integer", result.stderr)
                    self.assertIn("boolean", result.stderr)
                    self.assertEqual(result.stdout, "")

    def test_the_message_says_what_an_integer_looks_like(self):
        # A human reads this at load time; "got bool" is not actionable.
        result = run_bridge(json.dumps({"rerankDepth": True}))
        self.assertEqual(result.returncode, 1)
        self.assertIn("got a boolean", result.stderr)
        self.assertIn("whole number", result.stderr)

    def test_other_wrong_types_keep_their_own_refusal(self):
        # PRESERVE: only the boolean confusion is special-cased; a quoted number
        # and a fractional one are still refused for not being integers.
        for value in ("15", 15.5, [], {}):
            with self.subTest(value=value):
                result = run_bridge(json.dumps({"topK": value}))
                self.assertEqual(result.returncode, 1)
                self.assertIn("Validation Error", result.stderr)
                self.assertIn("must be an integer, got", result.stderr)
                self.assertNotIn("boolean", result.stderr)
                self.assertEqual(result.stdout, "")

    def test_the_crashing_value_is_never_emitted(self):
        # The round trip that matters: whatever the bridge prints for an integer
        # key, the MCP parses with `int(<value>)`. A boolean file now prints
        # nothing, while `int("true")` -- the exact call the MCP made on the
        # line the old bridge printed -- is the crash that no longer happens.
        result = run_bridge(json.dumps({"rerankDepth": True, "topK": True}))
        self.assertEqual(result.returncode, 1)
        self.assertEqual(result.stdout, "")
        self.assertNotIn("NAN_RERANK_DEPTH", result.stdout)
        self.assertNotIn("NAN_TOP_K", result.stdout)
        with self.assertRaises(ValueError):
            int("true")

    def test_every_integer_line_emitted_is_one_int_accepts(self):
        # The other half of the same round trip: for a valid file the bridge
        # prints a bare integer, so the MCP's int() cannot fail on it.
        for key in keys_of_type("integer"):
            with self.subTest(key=key):
                value = max(7, schema()[key].get("min", 0))
                result = run_bridge(json.dumps({key: value}))
                self.assertEqual(result.returncode, 0, result.stderr)
                lines = result.stdout.strip().split('\n')
                self.assertEqual(len(lines), 1)
                name, _, emitted = lines[0].partition('=')
                self.assertTrue(name.startswith(("NAN_", "JAI_CTX_", "RHIZOMA_")), name)
                self.assertEqual(int(emitted), value)

    def test_boolean_keys_still_take_true_and_false(self):
        # PRESERVE: the boolean type itself is untouched -- rejecting a boolean
        # where an integer belongs must not reject it where a boolean belongs.
        result = run_bridge(
            json.dumps(
                {
                    "useEngramCandidates": True,
                    "reviewMode": False,
                    "enabled": True,
                }
            )
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(
            result.stdout.strip().split('\n'), ["NAN_USE_ENGRAM_CANDIDATES=true"]
        )


class TestStringValuesStayOnOneLine(unittest.TestCase):
    """The bridge's output is one `KEY=value` line per variable, and the plugin
    builds the child environment by splitting it on newlines, so a string value
    that carries a line break injects a variable: `embedModel: "m\\nNAN_TOP_K=1"`
    validated and the second line reached the environment the tool runs with.
    That also let a settings file put `NAN_API_KEY` in the environment -- the one
    thing the schema refuses to hold -- and re-introduced the boolean-crash path
    through an integer variable that had never been validated as one.

    A value is one line, or it is refused. `urlparse` silently strips line
    breaks, so the URL keys needed this check too: a newline-carrying URL passed
    the URL validator and split the output line.
    """

    def _value_keys(self):
        for key in keys_of_type("string"):
            if schema()[key].get("format") == "url":
                yield key, "http://127.0.0.1:8000/v1\nNAN_TOP_K=1"
            else:
                yield key, "x\nNAN_TOP_K=1"

    def test_a_line_break_cannot_inject_a_variable(self):
        for key, value in self._value_keys():
            with self.subTest(key=key):
                result = run_bridge(json.dumps({key: value}))
                self.assertEqual(result.returncode, 1, result.stdout)
                self.assertIn("Validation Error", result.stderr)
                self.assertIn(key, result.stderr)
                self.assertIn("single line", result.stderr)
                self.assertEqual(result.stdout, "")
                self.assertNotIn("NAN_TOP_K", result.stdout)

    def test_a_carriage_return_is_refused(self):
        result = run_bridge(json.dumps({"embedModel": "m\rNAN_TOP_K=1"}))
        self.assertEqual(result.returncode, 1)
        self.assertIn("single line", result.stderr)
        self.assertEqual(result.stdout, "")

    def test_a_nul_is_refused(self):
        # It would not break the line protocol, but no environment can hold it.
        result = run_bridge(json.dumps({"embedModel": "m\u0000x"}))
        self.assertEqual(result.returncode, 1)
        self.assertIn("single line", result.stderr)
        self.assertEqual(result.stdout, "")

    def test_a_credential_smuggled_through_a_line_break_is_refused(self):
        result = run_bridge(
            json.dumps({"embedInstruction": "hi\nNAN_API_KEY=sk-not-a-real-key"})
        )
        self.assertEqual(result.returncode, 1)
        self.assertIn("single line", result.stderr)
        self.assertEqual(result.stdout, "")
        self.assertNotIn("NAN_API_KEY", result.stdout)
        self.assertNotIn("sk-not-a-real-key", result.stderr)

    def test_single_line_values_are_untouched(self):
        # PRESERVE: punctuation and spaces are ordinary text, not a line break.
        for value in ("retrieve: the relevant passage", "a=b c?d", "~/.engram/x.db"):
            with self.subTest(value=value):
                result = run_bridge(json.dumps({"embedInstruction": value}))
                self.assertEqual(result.returncode, 0, result.stderr)
                self.assertEqual(
                    result.stdout.strip().split('\n'),
                    [f"NAN_EMBED_INSTRUCTION={value}"],
                )


class TestGaiaSettingsKeys(unittest.TestCase):
    """Gaia, the opt-in memory caretaker (gaia.md G2): one nullable key per
    caretaker setting, mapped onto the new ``RHIZOMA_GAIA_*`` family.

    The family follows the conventions of the keys it resembles: the switch is
    a nullable boolean like ``localOnly``, the paths are nullable strings like
    ``localStorePath`` (paths, never endpoints, so no URL validator), the
    budgets are nullable integers with a minimum like ``telemetryMaxBytes``,
    and the agent endpoint is a nullable URL like ``embedBaseUrl``. No
    credential ships in the family: the agent's key stays in the environment
    (``RHIZOMA_GAIA_AGENT_API_KEY``, legacy ``NAN_API_KEY``), and the names
    pass the credential detector untouched.
    """

    KEYS = {
        "gaiaEnabled": "RHIZOMA_GAIA_ENABLED",
        "gaiaStorePath": "RHIZOMA_GAIA_STORE_PATH",
        "gaiaStateDir": "RHIZOMA_GAIA_STATE_DIR",
        "gaiaBatchSize": "RHIZOMA_GAIA_BATCH_SIZE",
        "gaiaMaxStateBytes": "RHIZOMA_GAIA_MAX_STATE_BYTES",
        "gaiaAgentModel": "RHIZOMA_GAIA_AGENT_MODEL",
        "gaiaAgentBaseUrl": "RHIZOMA_GAIA_AGENT_BASE_URL",
    }

    def test_each_key_converts_to_its_variable(self):
        sys.path.insert(0, os.path.join(REPO_ROOT, "tools", "settings"))
        import settings_bridge

        for key, variable in self.KEYS.items():
            with self.subTest(key=key):
                self.assertEqual(settings_bridge.MAPPING[key], variable)
                self.assertFalse(settings_bridge.is_forbidden_key(key))

    def test_absent_and_null_emit_nothing(self):
        for key in self.KEYS:
            with self.subTest(key=key):
                result = run_bridge(json.dumps({}))
                self.assertEqual(result.returncode, 0, result.stderr)
                self.assertNotIn(self.KEYS[key], result.stdout)
                result = run_bridge(json.dumps({key: None}))
                self.assertEqual(result.returncode, 0, result.stderr)
                self.assertNotIn(self.KEYS[key], result.stdout)

    def test_the_switch_and_the_budgets_refuse_their_wrong_types(self):
        for key, value in (
            ("gaiaEnabled", "yes"),
            ("gaiaEnabled", 1),
            ("gaiaBatchSize", "25"),
            ("gaiaBatchSize", True),
            ("gaiaBatchSize", 0),
            ("gaiaMaxStateBytes", "big"),
            ("gaiaMaxStateBytes", False),
        ):
            with self.subTest(key=key, value=value):
                result = run_bridge(json.dumps({key: value}))
                self.assertNotEqual(result.returncode, 0)
                self.assertIn("Validation Error", result.stderr)
                self.assertIn(key, result.stderr)
                self.assertEqual(result.stdout, "")

    def test_the_agent_endpoint_goes_through_the_url_validator(self):
        for value in ("ftp://host", "127.0.0.1:8082", "http://"):
            with self.subTest(value=value):
                result = run_bridge(json.dumps({"gaiaAgentBaseUrl": value}))
                self.assertNotEqual(result.returncode, 0)
                self.assertIn("Validation Error", result.stderr)
                self.assertIn("gaiaAgentBaseUrl", result.stderr)
        # A loopback URL -- the agent of the turn on a local server -- is the
        # shipped shape and passes untouched.
        result = run_bridge(
            json.dumps({"gaiaAgentBaseUrl": "http://127.0.0.1:8082/v1"})
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn(
            "RHIZOMA_GAIA_AGENT_BASE_URL=http://127.0.0.1:8082/v1",
            result.stdout,
        )

    def test_the_paths_are_not_put_through_the_url_validator(self):
        for value in ("~/.local/share/rhizoma/store.sqlite3", "-", "relative/x"):
            with self.subTest(value=value):
                result = run_bridge(json.dumps({"gaiaStorePath": value}))
                self.assertEqual(result.returncode, 0, result.stderr)
                self.assertIn(f"RHIZOMA_GAIA_STORE_PATH={value}", result.stdout)

    def test_a_credential_shaped_agent_key_is_still_refused(self):
        # PRESERVE: the family does not open the schema -- a credential-shaped
        # name inside the family's own vocabulary is refused as a credential.
        result = run_bridge(json.dumps({"gaiaAgentApiKey": "x"}))
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("not allowed", result.stderr)
        self.assertIn("gaiaAgentApiKey", result.stderr)

    def test_the_shipped_example_ships_the_family_as_null(self):
        example = os.path.join(REPO_ROOT, "pi", "rhizoma", "settings.example.json")
        with open(example, "r", encoding="utf-8") as f:
            shipped = json.load(f)
        for key in self.KEYS:
            self.assertIn(key, shipped)
            self.assertIsNone(shipped[key])
        result = subprocess.run(
            ['python3', 'tools/settings/settings_bridge.py', example],
            capture_output=True,
            text=True,
            cwd=REPO_ROOT,
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        for variable in self.KEYS.values():
            self.assertNotIn(variable, result.stdout)


class TestEngramBoundSetting(unittest.TestCase):
    """The Engram bound opt-in (odd/tasks/s6-backlog.md, T1 / S1): the bridge
    surface for ``RHIZOMA_ENGRAM_BOUND``, mapped field for field like the
    keyword-index opt-in.

    ``src/sources.py`` resolves the knob with the ``RHIZOMA_ANN`` /
    ``RHIZOMA_KEYWORD_INDEX`` rule -- only the literal ``1`` (surrounding
    whitespace ignored) turns it on -- so the key joins ``jaiStrict`` and
    ``keywordIndex`` in ``STRICT_SETTINGS`` and prints ``1``/``0``: a
    ``true``/``false`` spelling would be a silent no-op. Appended last in
    ``MAPPING`` and ``SCHEMA``; ``null`` and an absent key emit nothing, so a
    settings file that never mentions it emits exactly the lines it emitted
    before.
    """

    KEY = "engramBound"
    VARIABLE = "RHIZOMA_ENGRAM_BOUND"

    def test_the_key_converts_to_its_variable_with_the_literal_one(self):
        result = run_bridge(json.dumps({self.KEY: True}))
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(result.stdout, "RHIZOMA_ENGRAM_BOUND=1\n")

        off = run_bridge(json.dumps({self.KEY: False}))
        self.assertEqual(off.returncode, 0, off.stderr)
        self.assertEqual(off.stdout, "RHIZOMA_ENGRAM_BOUND=0\n")

    def test_absent_and_null_emit_nothing(self):
        for settings in ({}, {self.KEY: None}):
            with self.subTest(settings=settings):
                result = run_bridge(json.dumps(settings))
                self.assertEqual(result.returncode, 0, result.stderr)
                self.assertEqual(result.stdout.strip(), "")

    def test_a_non_boolean_is_refused(self):
        for value in ("yes", "on", 1, 0, []):
            with self.subTest(value=json.dumps(value)):
                result = run_bridge(json.dumps({self.KEY: value}))
                self.assertNotEqual(result.returncode, 0)
                self.assertIn("Validation Error", result.stderr)
                self.assertIn(self.KEY, result.stderr)
                self.assertIn("must be a boolean", result.stderr)
                self.assertEqual(result.stdout, "")

    def test_the_key_is_mapped_a_nullable_boolean_and_is_not_a_credential(self):
        sys.path.insert(0, os.path.join(REPO_ROOT, "tools", "settings"))
        import settings_bridge

        self.assertEqual(settings_bridge.MAPPING[self.KEY], self.VARIABLE)
        self.assertEqual(
            settings_bridge.SCHEMA[self.KEY], {"type": "boolean", "nullable": True}
        )
        self.assertFalse(settings_bridge.is_forbidden_key(self.KEY))

    def test_the_key_is_in_strict_settings_so_it_prints_the_literal_one(self):
        sys.path.insert(0, os.path.join(REPO_ROOT, "tools", "settings"))
        import settings_bridge

        self.assertIn(self.KEY, settings_bridge.STRICT_SETTINGS)
        self.assertEqual(settings_bridge.env_value(self.KEY, True), "1")
        self.assertEqual(settings_bridge.env_value(self.KEY, False), "0")

    def test_the_key_is_appended_last_in_mapping_and_schema(self):
        sys.path.insert(0, os.path.join(REPO_ROOT, "tools", "settings"))
        import settings_bridge

        mapping = list(settings_bridge.MAPPING)
        self.assertEqual(mapping[-1], self.KEY)
        self.assertEqual(mapping[-2], "keywordIndex")
        self.assertEqual(list(settings_bridge.SCHEMA)[-1], self.KEY)

    def test_the_emitted_literal_round_trips_into_the_resolver(self):
        """The bridge's text is the resolver's input: the printed ``1`` / ``0``
        are the spellings ``resolve_engram_bound`` honours on its env head."""
        sys.path.insert(0, os.path.join(REPO_ROOT, "src"))
        import sources

        for value in (True, False):
            with self.subTest(value=value):
                result = run_bridge(json.dumps({self.KEY: value}))
                self.assertEqual(result.returncode, 0, result.stderr)
                emitted = result.stdout.strip().partition("=")[2]
                self.assertEqual(
                    sources.resolve_engram_bound(env={self.VARIABLE: emitted}),
                    value,
                )

    def test_the_golden_example_file_ships_it_as_null(self):
        """The golden file is the example settings document this file pins:
        ``engramBound`` ships ``null`` there, so the golden stdout cannot move
        and an untouched install keeps the shipped default (off)."""
        self.assertIsNone(TestValidFileOutputIsUnchanged.SETTINGS[self.KEY])


class TestValidFileOutputIsUnchanged(unittest.TestCase):
    """PRESERVE: a settings file that validated before this change still
    validates and still emits byte-identical output.

    Every mapped key is set to a valid value and the whole stdout is pinned as a
    literal: a change to any line, its order or its formatting fails here.
    """

    SETTINGS = {
        "provider": "nan",
        "fusion": "gated",
        "rerankDepth": 15,
        "topK": 5,
        "cachePath": "/tmp/embeddings.json",
        "rerankCachePath": "/tmp/scores.json",
        "engramDb": "~/.engram/engram.db",
        "useEngramCandidates": True,
        # The standalone LocalStore path (audit-2026-12 S4), null for the same
        # reason as the other nullable keys: an untouched install keeps the
        # Engram candidate path and emits no line, so the golden stdout below
        # cannot move.
        "localStorePath": None,
        # The gaia caretaker family (gaia.md G2), null for the same reason:
        # an untouched install keeps the caretaker off and emits no line, so
        # the golden stdout below cannot move. They are mapped beside
        # `localStorePath` (the storage-path key the caretaker also reads as a
        # store fallback), not appended at the end, so the position-pinned
        # tails cannot move either.
        "gaiaEnabled": None,
        "gaiaStorePath": None,
        "gaiaStateDir": None,
        "gaiaBatchSize": None,
        "gaiaMaxStateBytes": None,
        "gaiaAgentModel": None,
        "gaiaAgentBaseUrl": None,
        "telemetryPath": "/tmp/telemetry.jsonl",
        "telemetryMaxBytes": 1048576,
        "timeoutSeconds": 45,
        "maxRetries": 2,
        "embedBaseUrl": "http://127.0.0.1:8000/v1",
        "embedModel": "qwen3-embedding",
        "embedInstruction": (
            "Given a web search query, retrieve relevant passages that answer the query"
        ),
        "embedMaxChars": 512,
        "rerankBaseUrl": "https://api.nan.builders/v1",
        "rerankModel": "rerank",
        "reviewMode": False,
        "enabled": True,
        "repoRoot": "/tmp/repo",
        "transport": "native",
        # The generic family added by T1. Every one is null here on purpose: the
        # golden stdout above is the byte-identical output of the legacy keys, and
        # an absent-or-null generic key must add no line to it.
        "jaiProvider": None,
        "jaiEmbedBaseUrl": None,
        "jaiEmbedModel": None,
        "jaiRerankBaseUrl": None,
        "jaiRerankModel": None,
        "jaiTimeoutSeconds": None,
        "jaiMaxRetries": None,
        "jaiMaxRetryWaitSeconds": None,
        "jaiStrict": None,
        # The local-only guard added by T6, null for the same reason: an
        # untouched install keeps the guard off and emits no line. It is mapped
        # beside `jaiStrict`, not appended at the end, so the line order every
        # position-pinned test asserts cannot move.
        "localOnly": None,
        # The per-tool switches added by T2, null for the same reason: an install
        # that never mentions them loads both tools, so they emit no line.
        "enableSmartSearch": None,
        "enableFindRelated": None,
        # The retrieval mode added by T3 (jai-context-retrieval), null for the
        # same reason: an untouched install stays in `read` mode and emits no
        # line, so the golden stdout below cannot move.
        "jaiContextMode": None,
        # The two write locations added by T4, null for the same reason: an
        # untouched install keeps the default paths under `~/.engram/…` and
        # emits no line.
        "jaiWikiPath": None,
        "jaiSidecarPath": None,
        # The rebrand key added by rhizoma-rebrand T2, null for the same
        # reason: an untouched install stays in `read` mode and emits no line.
        # It is mapped after the two write locations, last of all, so the line
        # order every position-pinned test asserts cannot move.
        "rhizomaMode": None,
        # The four per-tool switches added by product-evolution E7 (S15/S17),
        # null for the same reason: an untouched install loads every tool and
        # emits no line, so the golden stdout below cannot move. They are
        # mapped beside the switch family in MAPPING, not appended at the end
        # (the `localOnly` precedent), so the position-pinned tail cannot move
        # either.
        "enableBuildContext": None,
        "enableProspectiveDue": None,
        "enableTransactiveWhoKnows": None,
        "enableSchemaDerive": None,
        # The candidate-expansion capability switch added by product-evolution
        # E3b (S13/S15), null for the same reason: an untouched install keeps
        # the documented default (off) and emits no line, so the golden stdout
        # below cannot move.
        "candidateExpansion": None,
        # The two capability switches the bridge mapped for the audit backlog
        # (audit-2026-12 S3), null for the same reason: an untouched install
        # keeps the documented default (off) and emits no line, so the golden
        # stdout below cannot move.
        "modelPlacement": None,
        "outputGuardrail": None,
        # The keyword-index opt-in (P3b), null for the same reason: an
        # untouched install keeps the shipped default (off) and emits no line,
        # so the golden stdout above cannot move. It is appended last of the
        # older families in MAPPING, the appended-last family the bridge's
        # comment documents.
        "keywordIndex": None,
        # The Engram bound opt-in (odd/tasks/s6-backlog.md, T1 / S1), null for
        # the same reason: an untouched install keeps the shipped default (off)
        # and emits no line, so the golden stdout above cannot move. It is
        # appended last of all in MAPPING, after `keywordIndex`.
        "engramBound": None,
    }

    EXPECTED_STDOUT = (
        "NAN_PROVIDER=nan\n"
        "NAN_FUSION=gated\n"
        "NAN_RERANK_DEPTH=15\n"
        "NAN_TOP_K=5\n"
        "NAN_CACHE_PATH=/tmp/embeddings.json\n"
        "NAN_RERANK_CACHE_PATH=/tmp/scores.json\n"
        "NAN_ENGRAM_DB=~/.engram/engram.db\n"
        "NAN_USE_ENGRAM_CANDIDATES=true\n"
        "NAN_TELEMETRY_PATH=/tmp/telemetry.jsonl\n"
        "NAN_TELEMETRY_MAX_BYTES=1048576\n"
        "NAN_TIMEOUT=45\n"
        "NAN_MAX_RETRIES=2\n"
        "NAN_EMBED_BASE_URL=http://127.0.0.1:8000/v1\n"
        "NAN_EMBED_MODEL=qwen3-embedding\n"
        "NAN_EMBED_INSTRUCTION=Given a web search query, retrieve relevant passages that answer the query\n"
        "NAN_EMBED_MAX_CHARS=512\n"
        "NAN_RERANK_BASE_URL=https://api.nan.builders/v1\n"
        "NAN_RERANK_MODEL=rerank\n"
    )

    def test_the_whole_output_is_byte_identical(self):
        result = run_bridge(json.dumps(self.SETTINGS))
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(result.stderr, "")
        self.assertEqual(result.stdout, self.EXPECTED_STDOUT)

    def test_every_mapped_key_is_covered_by_that_golden_file(self):
        # The golden file is only evidence for the keys it sets.
        tools_dir = os.path.join(REPO_ROOT, "tools", "settings")
        if tools_dir not in sys.path:
            sys.path.insert(0, tools_dir)
        import settings_bridge

        self.assertEqual(set(settings_bridge.MAPPING) - set(self.SETTINGS), set())


if __name__ == "__main__":
    unittest.main()
