# skeleton-coding-memory

> **Current state (`fd6fefb`, `main`).** The research case `skeleton-coding-adoption`
> (`jai_labs/research/skeleton-coding-adoption/`) closed with verdict **`adopt`** (confianza media,
> 2026-12-24): Skeleton Coding adopted as a specification practice — a `## Skeleton` section
> (types, module boundaries, signatures, per-component contracts, invariants) on multi-component
> ODD feature documents — with a bounded spike as the first action and zero exit cost. This task
> file records the Rhizoma adaptation of that verdict: skeletons as versioned memory records. It
> is a longer-term exploration, not a wave with tasks. Durability note: `odd/` is git-ignored
> local material (`.gitignore:24`) — this file is durable locally but not tracked by git; the
> durable tracked record lives in `README.md` and code docstrings.

## Specs

- **S1** — Adapt the skeleton-coding verdict to Rhizoma as a task: explore representing design
  decisions (skeletons) as versioned memory records — decisions = requirements — so agents
  rewrite cleanly instead of accreting patches. User's request, verbatim:
  > VAle, entonces dejas propuestas adaptadas en cada uno de los productos que tenga sentido como tareas
- **S2** — Grounding in the research case: the verdict is `adopt` (confianza media) — structure +
  specs reduce test cost and erosion (Thm 2.1/2.2), and requirements invisible to outputs (Prop
  2.3) have the skeleton as their only control. The anti-"code slop" argument: a versioned
  skeleton record is the requirement an agent rewrites against; patch-on-patch accretion without
  a structural record is the failure mode the paper measures (−24.7% erosion with skeletons).
- **S3** — Rhizoma fit (exploration direction, no code in this task): a skeleton as a versioned
  memory record maps onto shipped memory-OS surfaces — `rhiz remember` (validated write + undo
  journal), bi-temporal invalidation (`contradiction`), the deterministic `memory_migration`
  adapter (external shapes → canonical record shape), and `LocalStore` version-gated restore.
  A superseded skeleton is invalidated, never deleted — the same invariant the memory wave
  enforces. Longer-term: when a feature document's skeleton changes, the new version supersedes
  the old as a record, and a writer rewrites against the current skeleton instead of patching
  the previous implementation.
- **S4** — Durability boundary: Rhizoma's `odd/` is git-ignored local material (skill contract:
  "ODD feature documents and task tables (git-ignored local material)"). This task file is
  durable locally but not tracked by git; anything that must survive as a tracked record belongs
  in `README.md` or code docstrings, per the repo map.

## Log

**L1** — the user's request that opened this feature, verbatim:

> VAle, entonces dejas propuestas adaptadas en cada uno de los productos que tenga sentido como tareas

**L2** — verdict reference recorded: `skeleton-coding-adoption` → `adopt`, confianza media
(2026-12-24). Primary actionable deliverable of that case is the `## Skeleton` section in the ODD
feature-document format (see `proposal.md`); this task adapts the same practice to Rhizoma's
memory surface as a versioned-record exploration. Falsifiers of the research case still stand
(spike benefit, stack reproduction, harness parser) and are not re-litigated here.

**L3** — scope decision: longer-term exploration only. No `src/`, `tools/`, `bench/` or test
changes; no new module; the harness package is untouched (the research case's out-of-scope note
applies). Any future implementation wave needs its own feature document and authorization.