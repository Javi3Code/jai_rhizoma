"""Wiki form as a neutral interchange surface (T5, S3/S4/S5).

Rules pinned here, and nothing else:

* ``extract_wikilinks`` reads ``[[Target]]``, ``[[Target|alias]]``,
  ``[[Target#Heading]]`` and ``[[Target#Heading|alias]]``; target identity is the
  text before the first ``|`` and the first ``#``, trimmed; results are unique
  and keep first-appearance order; malformed, empty and >200-char bodies are
  ignored; Unicode targets work.
* ``emit_wikilink`` / ``extract_wikilinks`` round-trip for every valid target and
  reject every target that could not round-trip (blank, brackets, ``|``, ``#``,
  newline, >200-char body).
* ``derive_backlinks`` resolves targets by exact slug first, then by a unique
  exact title, ignores unknown, ambiguous and self links, and lists every note
  (orphans with ``()``), keys sorted, values sorted and unique.
* ``lint`` reports exact, sorted tuples: own-line ``contradicts: <target>``
  markers between two notes, duplicate titles, own-line ``stale: <claim>``
  markers and orphan pages (zero inbound links from another note).
* ``capture`` groups by slug deterministically (sorted slugs, sorted unique
  items, unique-or-``mixed`` reason) independent of input order.
* ``apply_deltas`` is append-only (existing content is an exact prefix, title
  and sources untouched) and idempotent when applied twice.
* ``index_md`` / ``log_md`` are exact Markdown surfaces: the index catalog is
  sorted by slug, the log preserves entry order.
* read-only calls (lint, derive, index_md, log_md, capture, digest,
  resolve_wiki_dir) create or change nothing on disk; write helpers take a
  ``Path``, validate before writing, and leave the filesystem untouched on
  rejected input.
* no forbidden dependency (Engram, Obsidian, Neo4j, Letta, anything else) enters
  ``sys.modules``; only stdlib is imported and ``dependencies = []`` holds.
"""

import ast
import copy
import dataclasses
import subprocess
import sys
import tomllib
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parent.parent
if str(REPO / "src") not in sys.path:
    sys.path.insert(0, str(REPO / "src"))

import rhizoma.context.wiki_form as wiki_form  # noqa: E402
from rhizoma.context.wiki_form import (  # noqa: E402
    WIKI_DIR_LEGACY_ENV,
    ContextDelta,
    Digest,
    LintReport,
    WikiNote,
    append_log,
    apply_deltas,
    capture,
    derive_backlinks,
    digest,
    emit_wikilink,
    extract_wikilinks,
    index_md,
    lint,
    log_md,
    resolve_wiki_dir,
    write_index,
)

FORBIDDEN_TOP_LEVEL = {
    "engram",
    "gentle_engram",
    "neo4j",
    "obsidian",
    "letta",
    "mem0",
    "networkx",
    "openai",
    "requests",
    "httpx",
    "graphiti",
    "zep",
}


def _snapshot(root: Path):
    """Every file under *root* with its bytes, or None when *root* is absent."""
    if not root.exists():
        return None
    files = {}
    for path in sorted(root.rglob("*")):
        key = path.relative_to(root).as_posix()
        if path.is_file():
            files[key] = (path.read_bytes(), path.stat().st_mtime_ns)
        else:
            files[key] = ("dir",)
    return files


class TestWikilinks:
    def test_extract_plain_alias_heading_duplicates_unicode(self):
        text = (
            "See [[alpha]], [[Beta Page|be]], [[gamma#Section]], "
            "[[delta#Head|shown]], [[alpha]] again, [[  spaced  ]], "
            "[[ελληνικά]], [[日本語|語]], and [[beta#|x]]."
        )
        assert extract_wikilinks(text) == (
            "alpha",
            "Beta Page",
            "gamma",
            "delta",
            "spaced",
            "ελληνικά",
            "日本語",
            "beta",
        )
        assert extract_wikilinks("") == ()
        assert extract_wikilinks("no links here") == ()

    def test_extract_ignores_malformed(self):
        too_long = "x" * 201
        text = (
            "[[ ]] [[]] [[unclosed [[a[b]] [[a|b|c]] [[#only]] "
            f"[[a#]] [[{too_long}]] [[ok]] [[tail"
        )
        assert extract_wikilinks(text) == ("a", "ok")

    def test_emit_roundtrips_and_rejects_bad_input(self):
        assert emit_wikilink("alpha") == "[[alpha]]"
        assert emit_wikilink("alpha", None) == "[[alpha]]"
        assert emit_wikilink("alpha", "Alpha Page") == "[[alpha|Alpha Page]]"
        assert emit_wikilink(" alpha ") == "[[alpha]]"

        for target in ("alpha", "Beta Page", "ελληνικά", "日本語", "a_b-c.d"):
            assert extract_wikilinks(emit_wikilink(target)) == (target,)
            assert extract_wikilinks(emit_wikilink(target, "shown")) == (target,)

        for bad in ("", "   ", "a[b", "a]b", "a|b", "a#b", "a\nb", "a\rb", "x" * 201):
            with pytest.raises(ValueError):
                emit_wikilink(bad)

        for bad_label in ("", "   ", "a|b", "a\nb", "a[b", "a]b"):
            with pytest.raises(ValueError):
                emit_wikilink("alpha", bad_label)

        with pytest.raises(ValueError):
            emit_wikilink("alpha", "y" * 200)

    def test_backlinks_include_orphans_and_ignore_ambiguous(self):
        notes = (
            WikiNote(
                "alpha",
                "Alpha Page",
                "[[beta]] [[Gamma Title]] [[alpha]] [[ghost]] [[Twin]] [[one]]",
            ),
            WikiNote("beta", "Beta Page", "no links"),
            WikiNote("gamma", "Gamma Title", "[[alpha]] and [[beta|B]]"),
            WikiNote("delta", "Delta Page", "isolated"),
            WikiNote("one", "Twin", ""),
            WikiNote("two", "Twin", ""),
        )
        backlinks = derive_backlinks(notes)
        assert list(backlinks.keys()) == ["alpha", "beta", "delta", "gamma", "one", "two"]
        assert backlinks == {
            "alpha": ("gamma",),
            "beta": ("alpha", "gamma"),
            "delta": (),
            "gamma": ("alpha",),
            "one": ("alpha",),
            "two": (),
        }
        # Orphans are exactly the notes with an empty backlink tuple.
        assert sorted(slug for slug, sources in backlinks.items() if not sources) == [
            "delta",
            "two",
        ]

        # A link-looking title is never a link: only content is scanned.
        assert derive_backlinks((WikiNote("solo", "[[alpha]]", ""),)) == {"solo": ()}
        assert derive_backlinks(()) == {}

        with pytest.raises(ValueError):
            derive_backlinks((WikiNote("dup", "A", ""), WikiNote("dup", "B", "")))


class TestLint:
    def test_exact_report(self):
        notes = (
            WikiNote(
                "alpha",
                "Alpha",
                "contradicts: beta\nstale: cache is warm\nstale: cache is warm\n"
                "some text stale: ignored here\nlinks [[beta]]",
            ),
            WikiNote(
                "beta",
                "Beta",
                "contradicts: alpha\ncontradicts: ghost\ncontradicts: beta\n"
                "stale: old claim\nsee [[gamma]] and [[alpha]]",
            ),
            WikiNote("gamma", "Gamma", "stale:   "),
            WikiNote("delta", "Delta", "no links"),
            WikiNote("twin1", "Twin", ""),
            WikiNote("twin2", "Twin", ""),
        )
        report = lint(notes)
        assert report == LintReport(
            contradictions=(
                "alpha contradicts beta",
                "beta contradicts alpha",
                "duplicate title: Twin",
            ),
            stale_claims=("alpha: cache is warm", "beta: old claim"),
            orphan_pages=("delta", "twin1", "twin2"),
        )
        assert isinstance(report, LintReport)

    def test_clean_wiki_has_empty_report(self):
        notes = (WikiNote("a", "A", "[[b]]"), WikiNote("b", "B", "[[a]]"))
        assert lint(notes) == LintReport(contradictions=(), stale_claims=(), orphan_pages=())
        assert lint(()) == LintReport((), (), ())

    def test_rejects_duplicate_slugs_and_is_frozen(self):
        with pytest.raises(ValueError):
            lint((WikiNote("dup", "A", ""), WikiNote("dup", "B", "")))
        report = LintReport((), (), ())
        with pytest.raises(dataclasses.FrozenInstanceError):
            report.orphan_pages = ("x",)  # type: ignore[misc]


class TestCaptureAndDeltas:
    def test_capture_is_deterministic_and_grouped_by_slug(self):
        observations = [
            {"slug": "beta", "item": "second", "reason": "ingest"},
            {"slug": "alpha", "item": "z", "reason": "ingest"},
            {"slug": "beta", "item": "first", "reason": "ingest"},
            {"slug": "alpha", "item": "a", "reason": "ingest"},
            {"slug": "alpha", "item": "z", "reason": "ingest"},
            {"slug": "gamma", "item": "only", "reason": "review"},
            {"slug": "delta", "item": "one", "reason": "a"},
            {"slug": "delta", "item": "two", "reason": "b"},
            {"slug": "epsilon", "item": "defaulted"},
        ]
        expected = (
            ContextDelta("alpha", ("a", "z"), "ingest"),
            ContextDelta("beta", ("first", "second"), "ingest"),
            ContextDelta("delta", ("one", "two"), "mixed"),
            ContextDelta("epsilon", ("defaulted",), "captured"),
            ContextDelta("gamma", ("only",), "review"),
        )
        assert capture(observations) == expected
        assert capture(reversed(observations)) == expected
        assert capture([]) == ()
        assert capture(tuple(observations)) == expected

    def test_capture_rejects_bad_observations_without_side_effects(self):
        observations = [{"slug": "alpha", "item": "ok", "reason": "ingest"}]
        before = copy.deepcopy(observations)
        for bad in (
            [{"slug": "", "item": "x"}],
            [{"slug": "   ", "item": "x"}],
            [{"slug": "s", "item": ""}],
            [{"slug": "s", "item": "  "}],
            [{"slug": "s"}],
            [{"item": "x"}],
            [{"slug": 1, "item": "x"}],
            [{"slug": "s", "item": "x", "reason": 3}],
            ["not-a-mapping"],
            [("s", "x")],
        ):
            with pytest.raises(ValueError):
                capture(bad)
        assert observations == before

    def test_apply_deltas_append_only_and_idempotent(self):
        notes = (
            WikiNote("alpha", "Alpha", "# Alpha\n- existing\n", sources=("raw.md",)),
        )
        deltas = (
            ContextDelta("alpha", ("existing", "new item"), "ingest"),
            ContextDelta("beta", ("fresh", "later"), "ingest"),
        )
        result = apply_deltas(notes, deltas)
        assert result == (
            WikiNote(
                "alpha",
                "Alpha",
                "# Alpha\n- existing\n- new item",
                sources=("raw.md",),
            ),
            WikiNote("beta", "beta", "- fresh\n- later"),
        )
        # Append-only: existing content is an exact prefix, nothing rewritten.
        assert result[0].content.startswith(notes[0].content)
        assert notes[0].title == "Alpha" and notes[0].sources == ("raw.md",)

        # Idempotent: a second application is a no-op.
        assert apply_deltas(result, deltas) == result

        # Existing content without a trailing newline gets a separator only.
        no_newline = (WikiNote("a", "A", "old"),)
        appended = apply_deltas(no_newline, (ContextDelta("a", ("one", "two"), "r"),))
        assert appended[0].content == "old\n- one\n- two"
        assert appended[0].title == "A"

        # Empty existing content receives the bullets directly.
        empty = (WikiNote("a", "A", ""),)
        assert apply_deltas(empty, (ContextDelta("a", ("one",), "r"),))[0].content == "- one"

        # An empty delta changes nothing and invents no note.
        assert apply_deltas(notes, (ContextDelta("alpha", (), "r"),)) == notes
        assert apply_deltas(notes, (ContextDelta("beta", (), "r"),)) == notes

        # Input notes are never mutated in place.
        assert notes == (
            WikiNote("alpha", "Alpha", "# Alpha\n- existing\n", sources=("raw.md",)),
        )

    def test_apply_deltas_rejects_invalid_and_preserves_state(self):
        notes = (WikiNote("alpha", "Alpha", "orig"),)
        before = tuple(notes)
        for bad_deltas in (
            (ContextDelta("", ("x",), "r"),),
            (ContextDelta("   ", ("x",), "r"),),
            (ContextDelta("alpha", ("",), "r"),),
            (ContextDelta("alpha", ("   ",), "r"),),
            (ContextDelta("alpha", (1,), "r"),),
        ):
            with pytest.raises(ValueError):
                apply_deltas(notes, bad_deltas)
            assert notes == before
        with pytest.raises(ValueError):
            apply_deltas((WikiNote("dup", "A", ""), WikiNote("dup", "B", "")), ())

    def test_digest_combines_capture_and_lint(self):
        notes = (WikiNote("alpha", "Alpha", "[[beta]]"), WikiNote("beta", "Beta", ""))
        observations = [{"slug": "alpha", "item": "fact", "reason": "ingest"}]
        result = digest(observations, notes)
        assert isinstance(result, Digest)
        assert result.deltas == capture(observations)
        assert result.report == lint(notes)
        assert digest([], ()) == Digest((), LintReport((), (), ()))


class TestMarkdownSurfaces:
    def test_index_md_shape_and_order(self):
        notes = (
            WikiNote("beta", "Beta Page", "[[alpha]]", sources=("a.md", "b.md")),
            WikiNote("alpha", "Alpha Page", ""),
        )
        assert index_md(notes) == (
            "# Wiki Index\n"
            "\n"
            "- [[alpha]] \u2014 Alpha Page (sources: 0, backlinks: 1)\n"
            "- [[beta]] \u2014 Beta Page (sources: 2, backlinks: 0)\n"
        )
        assert index_md(()) == "# Wiki Index\n\n(no notes)\n"
        with pytest.raises(ValueError):
            index_md((WikiNote("dup", "A", ""), WikiNote("dup", "B", "")))

    def test_log_md_shape_and_order(self):
        entries = [
            {"at": "2026-12-15", "text": "ingested [[alpha]]"},
            "plain note",
            {"text": "no date", "at": "   "},
        ]
        assert log_md(entries) == (
            "# Wiki Log\n"
            "\n"
            "- 2026-12-15 \u2014 ingested [[alpha]]\n"
            "- plain note\n"
            "- no date\n"
        )
        # The log preserves caller order; it never sorts chronological entries.
        assert log_md(["b", "a"]).splitlines()[2:] == ["- b", "- a"]
        assert log_md(()) == "# Wiki Log\n"

        for bad in (
            [{"at": "2026-12-15"}],
            [{"text": ""}],
            [{"text": "   "}],
            [{"text": "line\nbreak"}],
            [{"text": "ok", "at": "date\nbreak"}],
            [{"text": 3}],
            [3],
        ):
            with pytest.raises(ValueError):
                log_md(bad)


class TestPathsAndFilesystem:
    def test_resolve_wiki_dir_is_injectable_and_creates_nothing(self, tmp_path):
        custom = tmp_path / "custom wiki"
        assert resolve_wiki_dir({"JAI_CTX_WIKI_DIR": str(custom)}) == custom
        assert not custom.exists()
        assert resolve_wiki_dir({}) == Path.home() / ".jai-context" / "wiki"
        assert resolve_wiki_dir({"JAI_CTX_WIKI_DIR": "   "}) == Path.home() / ".jai-context" / "wiki"
        assert resolve_wiki_dir({"JAI_CTX_WIKI_DIR": "~/w"} ) == Path.home() / "w"

    def test_rhizoma_wiki_dir_is_the_head_and_the_legacy_name_still_works(self):
        """``RHIZOMA_WIKI_DIR`` wins over ``JAI_CTX_WIKI_DIR`` (T1, S1); the
        legacy name keeps resolving when the new head is absent (S4)."""
        assert (
            resolve_wiki_dir(
                {"RHIZOMA_WIKI_DIR": "/rhizoma-wiki", "JAI_CTX_WIKI_DIR": "/legacy-wiki"}
            )
            == Path("/rhizoma-wiki")
        )
        assert resolve_wiki_dir({"JAI_CTX_WIKI_DIR": "/legacy-wiki"}) == Path("/legacy-wiki")
        assert WIKI_DIR_LEGACY_ENV == "JAI_CTX_WIKI_DIR"

    def test_read_only_calls_leave_filesystem_unchanged(self, tmp_path, monkeypatch):
        wiki_dir = tmp_path / "wiki"
        wiki_dir.mkdir()
        (wiki_dir / "alpha.md").write_text("seed [[beta]]", encoding="utf-8")

        # Point the resolver's default environment at this scratch dir too.
        monkeypatch.setenv("JAI_CTX_WIKI_DIR", str(wiki_dir))
        before = _snapshot(wiki_dir)

        notes = (
            WikiNote("alpha", "Alpha", "contradicts: beta\nstale: x\n[[beta]]"),
            WikiNote("beta", "Beta", ""),
        )
        observations = [{"slug": "beta", "item": "new", "reason": "ingest"}]

        derive_backlinks(notes)
        lint(notes)
        index_md(notes)
        log_md([{"at": "2026-12-15", "text": "entry"}])
        capture(observations)
        digest(observations, notes)
        resolve_wiki_dir()

        assert _snapshot(wiki_dir) == before

    def test_write_helpers_accept_path_and_reject_without_touching_disk(self, tmp_path):
        wiki_dir = tmp_path / "out" / "wiki"
        notes = (WikiNote("alpha", "Alpha Page", ""),)

        # Invalid input raises before creating anything on disk.
        with pytest.raises(ValueError):
            write_index(wiki_dir, (WikiNote("dup", "A", ""), WikiNote("dup", "B", "")))
        assert not wiki_dir.exists()
        with pytest.raises(ValueError):
            append_log(wiki_dir, {"text": ""})
        assert not wiki_dir.exists()

        index_path = write_index(wiki_dir, notes)
        assert index_path == wiki_dir / "index.md"
        assert index_path.read_text(encoding="utf-8") == index_md(notes)

        log_path = append_log(wiki_dir, {"at": "2026-12-15", "text": "ingested [[alpha]]"})
        assert log_path == wiki_dir / "log.md"
        first = log_path.read_text(encoding="utf-8")
        assert first == "# Wiki Log\n\n- 2026-12-15 \u2014 ingested [[alpha]]\n"

        # Append-only: a second entry extends the file, never rewrites its prefix.
        append_log(wiki_dir, "plain note")
        second = log_path.read_text(encoding="utf-8")
        assert second.startswith(first)
        assert second == first + "- plain note\n"

        # Rejected append leaves the stored log byte-identical.
        before_append = _snapshot(wiki_dir)
        with pytest.raises(ValueError):
            append_log(wiki_dir, {"at": "2026-12-15"})
        assert _snapshot(wiki_dir) == before_append

        # An existing log without a trailing newline still gets one separator.
        manual = tmp_path / "manual"
        manual.mkdir()
        (manual / "log.md").write_text("# Wiki Log\n- first", encoding="utf-8")
        append_log(manual, "second")
        assert (manual / "log.md").read_text(encoding="utf-8") == (
            "# Wiki Log\n- first\n- second\n"
        )


class TestNeutrality:
    def test_only_stdlib_imports_and_no_forbidden_module(self, tmp_path):
        source_path = REPO / "src" / "rhizoma" / "context" / "wiki_form.py"
        tree = ast.parse(source_path.read_text(encoding="utf-8"))
        imported = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                imported.update(alias.name.split(".")[0] for alias in node.names)
            elif isinstance(node, ast.ImportFrom) and node.module:
                imported.add(node.module.split(".")[0])
        assert imported <= set(sys.stdlib_module_names)
        assert not (imported & FORBIDDEN_TOP_LEVEL)

        script = (
            "import sys\n"
            f"sys.path.insert(0, {str(REPO / 'src')!r})\n"
            "before = set(sys.modules)\n"
            "import rhizoma.context.wiki_form as wiki_form\n"
            "wiki_form.lint((wiki_form.WikiNote('a', 'A', '[[a]]'),))\n"
            "wiki_form.capture([{'slug': 'a', 'item': 'x'}])\n"
            "wiki_form.index_md((wiki_form.WikiNote('a', 'A', ''),))\n"
            "wiki_form.log_md(['x'])\n"
            "new = set(sys.modules) - before\n"
            f"forbidden = {sorted(FORBIDDEN_TOP_LEVEL)!r}\n"
            "leaked = sorted(name for name in forbidden if name in sys.modules)\n"
            "non_stdlib = sorted(\n"
            "    name for name in new\n"
            "    if name.split('.')[0] not in sys.stdlib_module_names\n"
            "    and not name.startswith('rhizoma')\n"
            ")\n"
            "print(repr({'leaked': leaked, 'non_stdlib': non_stdlib}))\n"
        )
        completed = subprocess.run(
            [sys.executable, "-c", script],
            capture_output=True,
            text=True,
            cwd=str(tmp_path),
            check=False,
        )
        assert completed.returncode == 0, completed.stderr
        assert completed.stdout.strip() == "{'leaked': [], 'non_stdlib': []}"

        pyproject = tomllib.loads((REPO / "pyproject.toml").read_text(encoding="utf-8"))
        assert pyproject["project"]["dependencies"] == []

    def test_public_dataclass_shapes(self):
        note = WikiNote("slug", "Title", "content")
        assert (note.slug, note.title, note.content, note.sources) == (
            "slug",
            "Title",
            "content",
            (),
        )
        assert note.sources == ()
        with pytest.raises(dataclasses.FrozenInstanceError):
            note.content = "changed"  # type: ignore[misc]
        assert WikiNote("s", "T", "c", ("src",)) == WikiNote("s", "T", "c", ("src",))

        delta = ContextDelta("slug", ("item",), "reason")
        with pytest.raises(dataclasses.FrozenInstanceError):
            delta.reason = "other"  # type: ignore[misc]
        assert delta.items == ("item",)

        assert isinstance(extract_wikilinks("[[a]]"), tuple)
        assert isinstance(capture([]), tuple)
        assert isinstance(derive_backlinks(()), dict)
        assert isinstance(apply_deltas((), ()), tuple)
