#!/usr/bin/env bash
# HELP_BEGIN
# Install the Rhizoma local suite: the CLI launchers, the Pi/Gentle Shell
# extension copies, and the local-first bootstrap. The agent skills are
# local-only material under the git-ignored .agents/ directory (a clone from
# GitHub ships none): the installer installs skill copies only when they are present locally and reports honestly when there are none.
#
# Usage:
#   ./install.sh               install / clean reinstall (idempotent suite
#                              profile: run it twice and the second run
#                              reports everything unchanged)
#   ./install.sh --dry-run     show what would change, touch nothing
#   ./install.sh --uninstall   remove the installed extension copy, the
#                              installed skill copies and the CLI launchers
#                              this installer owns
#
# What a (re)install does:
#   - copies the extension (index.ts, settings.example.json, README.md) into
#     $PI_HOME/extensions/rhizoma, removing stale files of a previous installed
#     copy — never the live settings.json, never the local material under
#     scripts/. The scripts/nan_api_key.sh key helper is local-only material
#     (scripts/ is git-ignored, like .agents/, by owner decision): it is copied
#     only when this repository carries it locally, and otherwise reported as
#     skipped — the install still succeeds without it
#   - installs the agent skills from the repository's .agents/skills/ (local,
#     git-ignored material — not committed) into ~/.agents/skills/<name>/,
#     replacing any previous installed copy of each skill; when none are
#     present (a fresh clone ships none) the step reports
#     "skills installed: 0" and continues
#   - installs the CLI launchers ~/.local/bin/rhiz and the legacy alias
#     ~/.local/bin/jai-ctx: small POSIX sh shims that exec
#     "${RHIZOMA_PYTHON:-python3}" -m rhizoma_cli with PYTHONPATH at the
#     repository src. Each shim carries the ownership marker line
#     "# rhizoma-launcher: <name>" — that line is what marks a launcher as
#     ours. A file at a launcher path without the marker is foreign: the
#     install reports a conflict (exit 1) and never overwrites it. A file that
#     differs from the generated shim is updated; an identical one is left
#     unchanged; both are made executable.
#   - local-first bootstrap: the settings path is resolved from the shipped
#     chain (RHIZOMA_SETTINGS > legacy SMART_RETRIEVAL_SETTINGS >
#     ~/.pi/agent/rhizoma.json > the legacy files). When no settings file
#     exists there, the shipped `rhiz init` writes one (local-first: both
#     endpoints on loopback); an existing file is kept byte-identical and
#     reported as `settings: kept <path>`; a malformed one is refused loudly
#     (exit 1) without being modified. The shipped `rhiz doctor --no-probe`
#     then reports readiness (ok + issues) into the installer output.
#   - reports legacy pre-rename extension directories and leaves them intact
#   - writes $PI_HOME/rhizoma.json (never overwriting an existing file;
#     pre-rename settings files are migrated first), validates it through
#     settings_bridge.py and runs one offline smoke call
#
# Report format: one line per item with its action verb (created, updated,
# unchanged, kept, removed, skipped, conflict), ending with a summary line.
# No credential is ever read or printed. Exit 0 on success, non-zero on
# conflict or failure (the shipped convention).
#
# --uninstall removes the installed extension dir, only the installed skill
# copies whose names match the repository's skills, and the launchers whose
# marker line marks them as ours; foreign launcher files are kept. Your
# settings file, the repository skills and unrelated skills under
# ~/.agents/skills/ are kept.
#
# Nothing here needs root, and nothing outside your home agent dirs
# ($PI_HOME, ~/.agents/skills and ~/.local/bin) is touched. No credential is
# read or printed.
# HELP_END

set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PI_HOME="${PI_HOME:-$HOME/.pi/agent}"
EXT_DST="$PI_HOME/extensions/rhizoma"
SETTINGS="$PI_HOME/rhizoma.json"
AGENTS_SKILLS="$REPO_ROOT/.agents/skills"
USER_SKILLS="$HOME/.agents/skills"
LAUNCH_DIR="$HOME/.local/bin"
PYTHON="${PYTHON:-python3}"

# The CLI launchers this installer owns: the product CLI and the legacy alias.
LAUNCHER_NAMES="rhiz jai-ctx"
# The ownership marker: every generated shim carries a line starting with this
# prefix ("# rhizoma-launcher: <name>"). A file at a launcher path without the
# marker is foreign and never overwritten (conflict); with it, the installer
# may update or remove the file.
LAUNCHER_MARKER_PREFIX='# rhizoma-launcher:'

DRY=0
UNINSTALL=0
for arg in "$@"; do
  case "$arg" in
    --dry-run) DRY=1 ;;
    --uninstall) UNINSTALL=1 ;;
    -h|--help)
      awk '/^# HELP_BEGIN$/ { show = 1; next } /^# HELP_END$/ { show = 0 } show' \
        "${BASH_SOURCE[0]}" | sed 's/^# \{0,1\}//'
      exit 0
      ;;
    *) echo "unknown option: $arg" >&2; exit 2 ;;
  esac
done

say() { printf '%s\n' "$*"; }
run() { if [ "$DRY" = 1 ]; then say "  would: $*"; else "$@"; fi; }

# One counter per action verb of the report format; the summary line ends the run.
created=0
updated=0
unchanged=0
kept=0
removed=0
skipped=0
conflicts=0
failures=0

summary() {
  say ""
  say "summary: created=$created updated=$updated unchanged=$unchanged kept=$kept removed=$removed skipped=$skipped conflicts=$conflicts"
}

# Legacy pre-rename extension directories: report them, never delete them —
# they may hold user material from before the rename.
report_legacy_dirs() {
  for legacy in "$PI_HOME/extensions/jai-context-retrieval" "$PI_HOME/extensions/smart-retrieval"; do
    if [ -d "$legacy" ]; then
      say "  note: legacy pre-rename extension dir left intact: $legacy"
      say "        (user material — never deleted by this installer; remove it yourself if unwanted)"
    fi
  done
}

# Sanity: the pieces the extension and the bootstrap shell out to must exist here.
for required in tools/settings/settings_bridge.py tools/mcp/rhizoma_mcp.py src/rhizoma_core.py src/rhizoma_cli.py; do
  [ -f "$REPO_ROOT/$required" ] || { echo "error: $required missing — is this the repository root?" >&2; exit 1; }
done

# --- the CLI launchers (suite profile, product-evolution E8/S16) -------------

launcher_content() {
  # The deterministic shim body for launcher $1: POSIX sh, the ownership
  # marker line, PYTHONPATH at the repository src, and the interpreter
  # resolution "${RHIZOMA_PYTHON:-python3}" (no virtualenv requirement).
  name="$1"
  printf '%s\n' '#!/bin/sh'
  printf '%s\n' "# rhizoma-launcher: $name"
  printf '%s\n' '# Managed by rhizoma install.sh — a reinstall rewrites this file.'
  printf '%s\n' '# The marker line above is the ownership marker: remove it and the'
  printf '%s\n' '# installer treats this file as foreign and never touches it.'
  printf '%s\n' '# Resolution: "${RHIZOMA_PYTHON:-python3}" -m rhizoma_cli, PYTHONPATH at the repo src.'
  printf '%s\n' "PYTHONPATH=\"$REPO_ROOT/src\""
  printf '%s\n' 'export PYTHONPATH'
  printf '%s\n' 'exec "${RHIZOMA_PYTHON:-python3}" -m rhizoma_cli "$@"'
}

is_owned_launcher() {
  # A regular file carrying the ownership marker line.
  [ -f "$1" ] && grep -q "^${LAUNCHER_MARKER_PREFIX}" "$1" 2>/dev/null
}

write_launcher() {
  # Atomic write of the generated shim to $dst, executable.
  name="$1"
  dst="$2"
  tmp="$dst.tmp.$$"
  launcher_content "$name" > "$tmp"
  chmod +x "$tmp"
  mv -f "$tmp" "$dst"
}

install_launcher() {
  name="$1"
  dst="$LAUNCH_DIR/$name"
  if [ -e "$dst" ] || [ -L "$dst" ]; then
    if is_owned_launcher "$dst"; then
      if [ "$DRY" = 1 ]; then
        if launcher_content "$name" | cmp -s - "$dst"; then
          say "  launcher: unchanged $dst"
          unchanged=$((unchanged + 1))
        else
          say "  would update launcher: $dst"
          updated=$((updated + 1))
        fi
      elif launcher_content "$name" | cmp -s - "$dst"; then
        say "  launcher: unchanged $dst"
        unchanged=$((unchanged + 1))
        [ -x "$dst" ] || chmod +x "$dst"
      else
        write_launcher "$name" "$dst"
        say "  launcher: updated $dst"
        updated=$((updated + 1))
      fi
    else
      say "  launcher: conflict $dst (exists and is not managed by this installer — left untouched)"
      conflicts=$((conflicts + 1))
    fi
    return 0
  fi
  if [ "$DRY" = 1 ]; then
    say "  would create launcher: $dst"
    created=$((created + 1))
    return 0
  fi
  mkdir -p "$LAUNCH_DIR"
  write_launcher "$name" "$dst"
  say "  launcher: created $dst"
  created=$((created + 1))
}

uninstall_launcher() {
  name="$1"
  dst="$LAUNCH_DIR/$name"
  if [ ! -e "$dst" ] && [ ! -L "$dst" ]; then
    return 0
  fi
  if is_owned_launcher "$dst"; then
    if [ "$DRY" = 1 ]; then
      say "  would remove owned launcher: $dst"
      removed=$((removed + 1))
    else
      rm -f "$dst"
      say "  removed launcher: $dst"
      removed=$((removed + 1))
    fi
  else
    say "  launcher: kept $dst (foreign file — not managed by this installer)"
    kept=$((kept + 1))
  fi
}

# The settings path the shipped product resolves first (the chain of
# pi/rhizoma/index.ts settingsPath() and rhiz CLI _default_settings_path):
# RHIZOMA_SETTINGS > legacy SMART_RETRIEVAL_SETTINGS > rhizoma.json > the
# legacy files. When nothing exists, the canonical default is the init target.
resolve_settings_path() {
  if [ -n "${RHIZOMA_SETTINGS:-}" ]; then
    printf '%s' "$RHIZOMA_SETTINGS"
    return 0
  fi
  if [ -n "${SMART_RETRIEVAL_SETTINGS:-}" ]; then
    printf '%s' "$SMART_RETRIEVAL_SETTINGS"
    return 0
  fi
  if [ -f "$SETTINGS" ]; then
    printf '%s' "$SETTINGS"
    return 0
  fi
  for legacy in "$PI_HOME/jai-context-retrieval.json" "$PI_HOME/smart-retrieval.json"; do
    if [ -f "$legacy" ]; then
      printf '%s' "$legacy"
      return 0
    fi
  done
  printf '%s' "$SETTINGS"
}

# --- uninstall -----------------------------------------------------------------

if [ "$UNINSTALL" = 1 ]; then
  say "uninstall: removing the installed extension, the installed skill copies and the owned CLI launchers"
  say "  extension dir : $EXT_DST"
  run rm -rf "$EXT_DST"
  # Remove only the installed skill copies this installer owns: the directory
  # names of the repository's skills. Unrelated skills are never touched.
  removed_skills=0
  for skill in "$AGENTS_SKILLS"/*/; do
    [ -d "$skill" ] || continue
    [ -f "$skill/SKILL.md" ] || continue
    name="$(basename "$skill")"
    dst="$USER_SKILLS/$name"
    if [ -d "$dst" ]; then
      say "  installed skill : $dst"
      run rm -rf "$dst"
      removed=$((removed + 1))
      removed_skills=$((removed_skills + 1))
    fi
  done
  say "  installed skills removed: $removed_skills"
  # The launchers: only the marker-detected ones are ours; a foreign file at a
  # launcher path is kept, exactly as the extension and skills are kept.
  say "  CLI launchers : $LAUNCH_DIR"
  for name in $LAUNCHER_NAMES; do
    uninstall_launcher "$name"
  done
  report_legacy_dirs
  say "kept $SETTINGS (your settings file; delete it yourself if you want it gone)"
  say "kept $AGENTS_SKILLS (the repository skills — source material, never deleted)"
  say "kept unrelated skills under $USER_SKILLS"
  summary
  exit 0
fi

# --- install ---------------------------------------------------------------------

say "repository : $REPO_ROOT"
say "pi home    : $PI_HOME"
say "extension  : $EXT_DST"
say "settings   : $SETTINGS"
say "user skills: $USER_SKILLS"
say "launchers  : $LAUNCH_DIR"

say ""
say "1/7 installing the agent skills (.agents/skills/ -> $USER_SKILLS/)"
# The repository skills are local, git-ignored material (.agents/* is ignored),
# so a fresh host has none until this step copies them. An installed copy that
# already matches the repository copy is left untouched (unchanged); a missing
# or drifting one is replaced cleanly: the previous installed dir is removed
# (only inside $USER_SKILLS, never inside the repository) and the repo version
# copied recursively, so files the repo copy no longer has cannot survive.
installed_skills=0
for skill in "$AGENTS_SKILLS"/*/; do
  [ -d "$skill" ] || continue
  [ -f "$skill/SKILL.md" ] || continue
  src="${skill%/}"
  name="$(basename "$src")"
  dst="$USER_SKILLS/$name"
  files="$(find "$src" -type f | wc -l | tr -d ' ')"
  if [ "$DRY" = 1 ]; then
    if [ -d "$dst" ] && diff -rq "$src" "$dst" >/dev/null 2>&1; then
      say "  would keep skill '$name': $dst already matches the repository copy"
    else
      say "  would install skill '$name' ($files files): $src -> $dst"
    fi
    installed_skills=$((installed_skills + 1))
    continue
  fi
  if [ -d "$dst" ] && diff -rq "$src" "$dst" >/dev/null 2>&1; then
    say "  unchanged skill '$name' ($dst)"
    unchanged=$((unchanged + 1))
  else
    if [ -d "$dst" ]; then action="updated"; else action="created"; fi
    mkdir -p "$USER_SKILLS"
    [ ! -d "$dst" ] || rm -rf "$dst"
    cp -R "$src" "$dst"
    say "  $action skill '$name' ($files files): $dst"
    if [ "$action" = "created" ]; then
      created=$((created + 1))
    else
      updated=$((updated + 1))
    fi
  fi
  installed_skills=$((installed_skills + 1))
done
say "  skills installed: $installed_skills"

say ""
say "2/7 installing the extension files (clean over a previous copy)"
if [ -d "$EXT_DST" ]; then
  # Stale material of a previous installed copy: everything in the extension dir
  # that is not in the current manifest (index.ts, settings.example.json,
  # README.md, and the optional local-only scripts/nan_api_key.sh helper). The
  # live settings.json, the scripts/ local material and hidden files are never
  # touched.
  for entry in "$EXT_DST"/*; do
    [ -e "$entry" ] || continue
    name="$(basename "$entry")"
    case "$name" in
      index.ts|settings.example.json|README.md|settings.json|scripts) continue ;;
    esac
    if [ "$DRY" = 1 ]; then
      say "  would remove stale: $name"
    else
      rm -rf "$entry"
      say "  removed $name (stale material of a previous installed copy)"
      removed=$((removed + 1))
    fi
  done
else
  if [ "$DRY" = 1 ]; then
    say "  would create extension dir: $EXT_DST"
  else
    mkdir -p "$EXT_DST"
    say "  created extension dir: $EXT_DST"
    created=$((created + 1))
  fi
fi
for f in index.ts settings.example.json README.md; do
  src="$REPO_ROOT/pi/rhizoma/$f"
  dst="$EXT_DST/$f"
  if [ "$DRY" = 1 ]; then
    if [ -f "$dst" ] && cmp -s "$src" "$dst"; then
      say "  would keep $f (unchanged)"
    else
      say "  would copy $f -> $dst"
    fi
    continue
  fi
  if [ -f "$dst" ] && cmp -s "$src" "$dst"; then
    say "  unchanged $f"
    unchanged=$((unchanged + 1))
  else
    if [ -f "$dst" ]; then action="updated"; else action="created"; fi
    cp "$src" "$dst"
    say "  $action $f"
    if [ "$action" = "created" ]; then
      created=$((created + 1))
    else
      updated=$((updated + 1))
    fi
  fi
done
# Key helper: the extension resolves it at <ext>/scripts (installed) or repo
# scripts/, and the helper is local-only material (scripts/ is git-ignored, like
# .agents/ by owner decision): a clone from GitHub ships none, so the copy is
# conditional and an absent helper is reported skipped, never a failure. The
# keyless loopback provider (Jai inference / omlx) needs no key at all, and the
# helper only exists for a remote keyed provider.
src_helper="$REPO_ROOT/scripts/nan_api_key.sh"
dst_helper="$EXT_DST/scripts/nan_api_key.sh"
if [ ! -f "$src_helper" ]; then
  if [ "$DRY" = 1 ]; then
    say "  would skip scripts/nan_api_key.sh (local-only material, not present in this copy)"
  else
    say "  skipped scripts/nan_api_key.sh (local-only material, not present in this copy)"
    skipped=$((skipped + 1))
  fi
elif [ "$DRY" = 1 ]; then
  say "  would copy scripts/nan_api_key.sh -> $dst_helper"
else
  mkdir -p "$EXT_DST/scripts"
  if [ -f "$dst_helper" ] && cmp -s "$src_helper" "$dst_helper"; then
    say "  unchanged scripts/nan_api_key.sh"
    unchanged=$((unchanged + 1))
  else
    if [ -f "$dst_helper" ]; then action="updated"; else action="created"; fi
    cp "$src_helper" "$dst_helper"
    say "  $action scripts/nan_api_key.sh"
    if [ "$action" = "created" ]; then
      created=$((created + 1))
    else
      updated=$((updated + 1))
    fi
  fi
  chmod +x "$dst_helper"
fi
report_legacy_dirs

say ""
say "3/7 writing settings (never overwriting an existing file)"
# Migration chain (S4): the pre-rename settings files keep their config. The
# first one that exists is migrated to the new rhizoma.json with its repoRoot
# refreshed, so an existing install keeps its own configuration instead of
# silently falling back to shipped defaults. The extension prefers the new
# file and only reads the legacy ones when the new is absent, so without this
# migration an existing config would be ignored.
LEGACY_SETTINGS=""
for candidate in "$PI_HOME/jai-context-retrieval.json" "$PI_HOME/smart-retrieval.json"; do
  if [ -f "$candidate" ]; then LEGACY_SETTINGS="$candidate"; break; fi
done
if [ -f "$SETTINGS" ]; then
  if [ "$DRY" = 1 ]; then
    say "  would keep $SETTINGS (never overwriting an existing file)"
  else
    say "  kept $SETTINGS"
    kept=$((kept + 1))
  fi
elif [ -n "$LEGACY_SETTINGS" ]; then
  # Migrate the pre-rename settings file so an existing install keeps its own
  # configuration instead of silently falling back to shipped defaults.
  if [ "$DRY" = 1 ]; then
    say "  would migrate $LEGACY_SETTINGS -> $SETTINGS (repoRoot=$REPO_ROOT)"
  else
    "$PYTHON" - "$LEGACY_SETTINGS" "$SETTINGS" "$REPO_ROOT" <<'PY'
import json, sys
src, dst, root = sys.argv[1], sys.argv[2], sys.argv[3]
data = json.load(open(src, encoding="utf-8"))
data["repoRoot"] = root
with open(dst, "w", encoding="utf-8") as fh:
    json.dump(data, fh, indent=2)
    fh.write("\n")
PY
    say "  created $SETTINGS (migrated from $LEGACY_SETTINGS, existing config preserved)"
    created=$((created + 1))
    say "  kept $LEGACY_SETTINGS (pre-rename file, left in place)"
    kept=$((kept + 1))
  fi
else
  # repoRoot is mandatory for a copied install: a copy has no relative route home.
  if [ "$DRY" = 1 ]; then
    say "  would write $SETTINGS with repoRoot=$REPO_ROOT"
  else
    "$PYTHON" - "$REPO_ROOT/pi/rhizoma/settings.example.json" "$SETTINGS" "$REPO_ROOT" <<'PY'
import json, sys
src, dst, root = sys.argv[1], sys.argv[2], sys.argv[3]
data = json.load(open(src, encoding="utf-8"))
data["repoRoot"] = root
with open(dst, "w", encoding="utf-8") as fh:
    json.dump(data, fh, indent=2)
    fh.write("\n")
PY
    say "  created $SETTINGS (repoRoot=$REPO_ROOT)"
    created=$((created + 1))
  fi
fi

say ""
say "4/7 validating the settings against the real schema"
if [ "$DRY" = 1 ]; then
  say "  would run: settings_bridge.py $SETTINGS"
else
  if ! "$PYTHON" "$REPO_ROOT/tools/settings/settings_bridge.py" "$SETTINGS" >/dev/null; then
    echo "error: settings failed validation (see message above)" >&2
    exit 1
  fi
  say "  valid"
fi

say ""
say "5/7 installing the CLI launchers ($LAUNCH_DIR)"
for name in $LAUNCHER_NAMES; do
  install_launcher "$name"
done

say ""
say "6/7 local-first bootstrap (settings chain, rhiz init when missing, rhiz doctor)"
# Resolve the settings path from the shipped chain, then: an existing file is
# kept byte-identical (never touched), a missing one is written by the shipped
# `rhiz init` (local-first: both endpoints on loopback), and a malformed one is
# refused loudly without being modified. The bootstrap runs before the smoke
# call so a malformed settings file is reported cleanly, never through a
# traceback from a later step.
resolved="$(resolve_settings_path)"
if [ -f "$resolved" ]; then
  if ! "$PYTHON" -c 'import json, sys; json.load(open(sys.argv[1], encoding="utf-8"))' "$resolved" >/dev/null 2>&1; then
    say "  error: settings: malformed $resolved — left untouched"
    echo "error: settings: malformed $resolved — left untouched; fix or remove it manually" >&2
    exit 1
  fi
  if [ "$DRY" = 1 ]; then
    say "  settings: kept $resolved (dry run: verified parseable; never modified)"
  else
    say "  settings: kept $resolved"
  fi
  kept=$((kept + 1))
else
  if [ "$DRY" = 1 ]; then
    say "  would run: rhiz init --path $resolved (local-first bootstrap)"
  else
    if ! PYTHONPATH="$REPO_ROOT/src" "$PYTHON" -m rhizoma_cli init --path "$resolved" >/dev/null; then
      echo "error: rhiz init failed for $resolved" >&2
      exit 1
    fi
    say "  settings: created $resolved (rhiz init, local-first)"
    created=$((created + 1))
  fi
fi
if [ "$DRY" = 1 ]; then
  say "  would run: rhiz doctor --no-probe"
else
  doc_rc=0
  doc_json="$(PYTHONPATH="$REPO_ROOT/src" "$PYTHON" -m rhizoma_cli doctor --no-probe 2>/dev/null)" || doc_rc=$?
  if [ "$doc_rc" = 0 ]; then
    doc_report="$("$PYTHON" - "$doc_json" <<'PY'
import json, sys
doc = json.loads(sys.argv[1])
issues = doc.get("issues") or []
print(f"ok={str(bool(doc.get('ok'))).lower()}, issues={len(issues)}")
for issue in issues:
    print(f"    issue: {issue}")
PY
)"
    say "  doctor: $doc_report"
  else
    say "  doctor: failed (rhiz doctor exit $doc_rc — run 'rhiz doctor --no-probe' for the report)"
    failures=$((failures + 1))
  fi
fi

say ""
say "7/7 end-to-end smoke test (one real call, no Pi needed)"
if [ "$DRY" = 1 ]; then
  say "  would run: settings_bridge.py $SETTINGS --call smart_search"
else
  out="$("$PYTHON" "$REPO_ROOT/tools/settings/settings_bridge.py" "$SETTINGS" \
        --call smart_search --args '{"query":"smoke test","keyword_results":[{"id":1,"title":"t","content":"c","keyword_score":1.0}]}')"
  case "$out" in
    *"hybrid_score"*) say "  ok: returned a ranked result with the full contract" ;;
    *) echo "error: unexpected output: $out" >&2; exit 1 ;;
  esac
fi

summary
if [ "$conflicts" -gt 0 ] || [ "$failures" -gt 0 ]; then
  exit 1
fi

say ""
say "done."
say ""
say "Next: reload the Pi session (new tools appear without reinstalling). Then:"
say "  - the tools are 'smart_search' and 'find_related' (transport=native)"
if [ "$installed_skills" -gt 0 ]; then
  say "  - the skills are installed under $USER_SKILLS (a session reload picks them up)"
else
  say "  - no agent skills were installed: .agents/skills/ is local-only material and this copy ships none"
fi
say "  - the CLI is $LAUNCH_DIR/rhiz (legacy alias jai-ctx); if that dir is not on"
say "    your PATH, add it, or set RHIZOMA_PYTHON to point the launchers at your Python"
say "  - to switch to the MCP route, set \"transport\": \"mcp\" in $SETTINGS"
say "  - to use a remote keyed provider, keep the local scripts/nan_api_key.sh helper (scripts/ is local-only material, never committed); the default loopback Jai inference needs no key"
say "  - to turn the plugin off without uninstalling, set \"enabled\": false"
say "  - to undo: $0 --uninstall"