#!/usr/bin/env bash
# HELP_BEGIN
# Install rhizoma into the Pi agent home so Gentle Shell can use it.
#
# Usage:
#   ./install.sh               install / clean reinstall (idempotent)
#   ./install.sh --dry-run     show what would change, touch nothing
#   ./install.sh --uninstall   remove the installed extension copy and the
#                              installed skill copies this installer owns
#
# What a (re)install does:
#   - copies the extension (index.ts, settings.example.json, README.md and the
#     scripts/nan_api_key.sh helper) into $PI_HOME/extensions/rhizoma, removing
#     stale files of a previous installed copy — never the live settings.json,
#     never the local material under scripts/
#   - installs the agent skills from the repository's .agents/skills/ (local,
#     git-ignored material — not committed) into ~/.agents/skills/<name>/,
#     replacing any previous installed copy of each skill
#   - reports legacy pre-rename extension directories and leaves them intact
#   - writes $PI_HOME/rhizoma.json (never overwriting an existing file;
#     pre-rename settings files are migrated first), validates it through
#     settings_bridge.py and runs one offline smoke call
#
# --uninstall removes the installed extension dir and only the installed skill
# copies whose names match the repository's skills. Your settings file, the
# repository skills and unrelated skills under ~/.agents/skills/ are kept.
#
# Nothing here needs root, and nothing outside your home agent dirs
# ($PI_HOME and ~/.agents/skills) is touched. No credential is read or printed.
# HELP_END

set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PI_HOME="${PI_HOME:-$HOME/.pi/agent}"
EXT_DST="$PI_HOME/extensions/rhizoma"
SETTINGS="$PI_HOME/rhizoma.json"
AGENTS_SKILLS="$REPO_ROOT/.agents/skills"
USER_SKILLS="$HOME/.agents/skills"
PYTHON="${PYTHON:-python3}"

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

# Sanity: the pieces the extension shells out to must exist here.
for required in tools/settings/settings_bridge.py tools/mcp/rhizoma_mcp.py src/rhizoma_core.py; do
  [ -f "$REPO_ROOT/$required" ] || { echo "error: $required missing — is this the repository root?" >&2; exit 1; }
done

if [ "$UNINSTALL" = 1 ]; then
  say "uninstall: removing the installed extension and the installed skill copies"
  say "  extension dir : $EXT_DST"
  run rm -rf "$EXT_DST"
  # Remove only the installed skill copies this installer owns: the directory
  # names of the repository's skills. Unrelated skills are never touched.
  removed=0
  for skill in "$AGENTS_SKILLS"/*/; do
    [ -d "$skill" ] || continue
    [ -f "$skill/SKILL.md" ] || continue
    name="$(basename "$skill")"
    dst="$USER_SKILLS/$name"
    if [ -d "$dst" ]; then
      say "  installed skill : $dst"
      run rm -rf "$dst"
      removed=$((removed + 1))
    fi
  done
  say "  installed skills removed: $removed"
  report_legacy_dirs
  say "kept $SETTINGS (your settings file; delete it yourself if you want it gone)"
  say "kept $AGENTS_SKILLS (the repository skills — source material, never deleted)"
  say "kept unrelated skills under $USER_SKILLS"
  exit 0
fi

say "repository : $REPO_ROOT"
say "pi home    : $PI_HOME"
say "extension  : $EXT_DST"
say "settings   : $SETTINGS"
say "user skills: $USER_SKILLS"

say ""
say "1/5 installing the agent skills (.agents/skills/ -> $USER_SKILLS/)"
# The repository skills are local, git-ignored material (.agents/* is ignored),
# so a fresh host has none until this step copies them. Each installed copy is
# replaced cleanly: the previous installed dir is removed (only inside
# $USER_SKILLS, never inside the repository) and the repo version copied
# recursively, so files the repo copy no longer has cannot survive.
installed_skills=0
for skill in "$AGENTS_SKILLS"/*/; do
  [ -d "$skill" ] || continue
  [ -f "$skill/SKILL.md" ] || continue
  src="${skill%/}"
  name="$(basename "$src")"
  dst="$USER_SKILLS/$name"
  files="$(find "$src" -type f | wc -l | tr -d ' ')"
  if [ "$DRY" = 1 ]; then
    say "  would install skill '$name' ($files files): $src -> $dst"
  else
    mkdir -p "$USER_SKILLS"
    [ ! -d "$dst" ] || rm -rf "$dst"
    cp -R "$src" "$dst"
    say "  installed skill '$name' ($files files): $dst"
  fi
  installed_skills=$((installed_skills + 1))
done
say "  skills installed: $installed_skills"

say ""
say "2/5 installing the extension files (clean over a previous copy)"
run mkdir -p "$EXT_DST"
# Stale material of a previous installed copy: everything in the extension dir
# that is not in the current manifest (index.ts, settings.example.json,
# README.md, scripts/nan_api_key.sh). The live settings.json, the scripts/
# local material and hidden files are never touched.
if [ -d "$EXT_DST" ]; then
  for entry in "$EXT_DST"/*; do
    [ -e "$entry" ] || continue
    name="$(basename "$entry")"
    case "$name" in
      index.ts|settings.example.json|README.md|settings.json|scripts) continue ;;
    esac
    run rm -rf "$entry"
    [ "$DRY" = 1 ] || say "  removed stale: $name"
  done
fi
for f in index.ts settings.example.json README.md; do
  run cp "$REPO_ROOT/pi/rhizoma/$f" "$EXT_DST/$f"
done
# Key helper: the extension resolves it at <ext>/scripts (installed) or repo scripts/.
run mkdir -p "$EXT_DST/scripts"
run cp "$REPO_ROOT/scripts/nan_api_key.sh" "$EXT_DST/scripts/nan_api_key.sh"
run chmod +x "$EXT_DST/scripts/nan_api_key.sh"
report_legacy_dirs

say ""
say "3/5 writing settings (never overwriting an existing file)"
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
  say "  exists, left alone: $SETTINGS"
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
    say "  migrated $LEGACY_SETTINGS -> $SETTINGS (existing config preserved)"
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
    say "  wrote $SETTINGS (repoRoot=$REPO_ROOT)"
  fi
fi

say ""
say "4/5 validating the settings against the real schema"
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
say "5/5 end-to-end smoke test (one real call, no Pi needed)"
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

say ""
say "done."
say ""
say "Next: reload the Pi session (new tools appear without reinstalling). Then:"
say "  - the tools are 'smart_search' and 'find_related' (transport=native)"
say "  - the skills are installed under $USER_SKILLS (a session reload picks them up)"
say "  - to switch to the MCP route, set \"transport\": \"mcp\" in $SETTINGS"
say "  - to turn the plugin off without uninstalling, set \"enabled\": false"
say "  - to undo: $0 --uninstall"