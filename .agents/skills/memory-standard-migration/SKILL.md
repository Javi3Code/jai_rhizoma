---
name: memory-standard-migration
description: "Trigger: migrate memories from another system into Rhizoma — Mem0, LangMem, OpenAI memory exports, plain JSON, or Markdown note exports. Workflow for understanding an external memory standard and adapting its extraction to Rhizoma's injection shape through the deterministic adapter layer."
license: Apache-2.0
metadata:
  author: javi3code
  version: "1.0"
---

## Activation Contract

Use when the user wants to bring memories from an external system (Mem0, LangMem,
OpenAI memory, a generic memory JSON, or Markdown notes) into Rhizoma. The LLM
does the understanding and the mapping decisions; the deterministic layer does
the transformation. Do NOT hand-write store rows or bypass the adapter.

## Workflow

1. **Identify the standard.** Read the export format and name it: Mem0, LangMem,
   OpenAI memory, plain JSON, or Markdown notes. Record the record shape: which
   fields carry text, which carry metadata, how timestamps and tags appear.
2. **Map fields to the injection shape.** Decide, per external field, how it maps
   onto an `Observation` (see contract below): text content, title, source
   provenance, tags, validity window. Unmappable fields are dropped, never
   invented.
3. **Normalize tags.** External tag strings become Rhizoma tag slugs: lowercased,
   every run of non-alphanumeric characters collapsed to `-` and trimmed
   (`src/memory_schema.py`). Whitespace-only tags and tags with an empty slug are
   no tags.
4. **Hand off to the deterministic adapter.** Feed the mapped records to
   `src/memory_migration.py` (T1). The LLM never transforms records itself once
   the mapping is decided.
5. **Collapse and invalidate.** The adapter reuses `dedup.find_duplicates` to
   collapse paraphrases within the batch and `contradiction` invalidation — not
   deletion — for superseded records. Report both outcomes.
6. **Inject.** Injection goes through the existing write path (`rhiz migrate`,
   T2: remember validation, secret filter, undo journal, version-1 store). Never
   write the store directly.

## Deterministic layer contract (`src/memory_migration.py`, T1)

- `adapt_record` / `adapt_batch`: pure functions mapping external record shapes
  (plain JSON, Markdown notes, generic memory JSON) to canonical
  `Observation` / LocalStore rows. Stdlib-only, no I/O.
- `Observation` fields (`src/memory_stack.py`): `id`, `title`, `content`,
  `source` (provenance, default `""`), `tags` (normalized tuple), `valid_from`
  (optional validity window), `salience` in `[0.0, 1.0]`, `valence` in
  `[-1.0, 1.0]`. Frozen dataclass; invalid affective values raise `ValueError`.
- Tag slugs: the grouping normalization in `src/memory_schema.py` — a tag groups
  by its slug, so `"Deploy Ops"`, `"deploy ops"` and `"deploy-ops"` share one
  group.
- Dedup: `dedup.find_duplicates` returns transitive groups; within a group the
  highest `hybrid_score` wins and an exact tie goes to the earlier candidate.
- Invalidation: superseded records are invalidated through `contradiction`
  (`decide` / `invalidations_from_decisions`), never deleted.

## Rules

- One standard per migration run; do not mix shapes in one batch.
- The mapping decision is the LLM's; the transformation is the adapter's.
- No quality claim without a measured number.