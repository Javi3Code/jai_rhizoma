#!/usr/bin/env bash
# HELP_BEGIN
# Install the Rhizoma Rust distribution: the `rhiz` CLI, its audited legacy
# alias `jai-ctx` and the `rhizoma-mcp` stdio MCP server. Rust-first,
# idempotent and offline-capable. This installer replaces the Python-era
# coming-started suite installer: it builds the Rust workspace (or reuses an
# existing release build), installs the binaries into the prefix atomically,
# and never reads, writes or prints settings, credentials or user memory.
#
# Usage:
#   ./install.sh                     reproducible build: `cargo build --release
#                                    --offline --locked` against the committed Cargo.lock,
#                                    then install `rhiz`/`jai-ctx`/`rhizoma-mcp`
#                                    atomically
#   ./install.sh --allow-online-fetch
#                                    one-time `cargo build --release --locked` (no
#                                    --offline) to populate the cargo cache on
#                                    a connected host; afterwards plain
#                                    ./install.sh works offline again
#   ./install.sh --no-build          install the binaries already present in
#                                    target/release (default: $REPO/target/release,
#                                    or $CARGO_TARGET_DIR/release when set); when
#                                    that build predates rhizoma-mcp, rhiz and
#                                    jai-ctx are installed and rhizoma-mcp is
#                                    skipped with a warning instead of failing
#   ./install.sh --prefix <dir>      install into <dir> (default ~/.local/bin)
#   ./install.sh --dry-run           show what would change, touch nothing
#   ./install.sh --extensions        opt-in: after the binaries, sync the Rust-era
#                                    Pi/Gentle Shell extension from pi/rhizoma/ into
#                                    ~/.pi/agent/extensions/rhizoma and
#                                    ~/.gentle-shell/agent/extensions/rhizoma
#                                    atomically (idempotent; never writes settings,
#                                    skills, the Engram DB or Gaia state)
#   ./install.sh --gentle-shell      alias of --extensions
#   ./install.sh --check             report the installed binaries' paths, kinds
#                                    and versions, the release build state and the
#                                    extension state; never builds, installs or
#                                    modifies anything
#   ./install.sh --uninstall         remove ONLY the Rust binaries symlinks this
#                                    installer installed, and restore any backed-up
#                                    Python-era shim; also remove ONLY extension
#                                    copies this installer installed (foreign files
#                                    are backed up/restored); never touches
#                                    settings, skills, the Engram DB, Gaia state,
#                                    Rust stores or the Python source
#   ./install.sh --help              this text
#
# What a (re)install does:
#   1. build: `cargo build --release --offline --locked` in the repository (committed
#      Cargo.lock, no network). When the offline build fails because the cargo
#      registry cache or a vendored directory is missing, the installer stops
#      with a clear error pointing at docs/deployment/README.md
#      (section "Offline install") and names `--allow-online-fetch` as the
#      one-time cache-population path. `--no-build` skips the build entirely.
#   2. per binary (rhiz, jai-ctx, rhizoma-mcp):
#      - a file already identical to the release binary is left unchanged and
#        recorded in the manifest (idempotent: a second run changes nothing);
#      - a Python-era shim (a POSIX sh launcher carrying the ownership marker
#        line "# rhizoma-launcher: <name>") or a symlink is backed up into
#        $XDG_DATA_HOME/rhizoma2/installer-backups/<UTC timestamp>/<name>
#        before being replaced, so the cut-over stays reversible while the
#        Python system remains installed;
#      - a previous Rust binary this installer recorded in its manifest is
#        replaced;
#      - any other file at the path is foreign: the installer reports a
#        conflict, changes nothing and exits 1.
#   3. each binary is installed atomically (copy to a temp file in the target
#      directory, chmod 755, then mv over the destination).
#   4. the install is recorded in $XDG_DATA_HOME/rhizoma2/installer/manifest.tsv
#      (name, path, sha256, version, shim backup path, timestamp) — that record
#      is what `--check` reports and what `--uninstall` uses.
#   5. with --extensions (or --gentle-shell), pi/rhizoma/ is synced into
#      ~/.pi/agent/extensions/rhizoma and ~/.gentle-shell/agent/extensions/rhizoma
#      file by file, atomically; a previous file this installer recorded is
#      replaced, an identical file is left unchanged, and any foreign file is
#      backed up into $XDG_DATA_HOME/rhizoma2/installer-backups/<UTC timestamp>/
#      extensions/<host>/ before being replaced. Ownership is recorded in
#      $XDG_DATA_HOME/rhizoma2/installer/extensions-manifest.tsv.
#
# Report format: one line per item with its action verb (created, updated,
# unchanged, backed-up, kept, removed, skipped, conflict) and a final summary
# line. Exit 0 on success, 1 on a conflict or failure, 2 on a usage refusal.
# Nothing here needs root, and nothing outside the prefix,
# $XDG_DATA_HOME/rhizoma2/, the repository's own target directory and (with
# --extensions) the two host extension directories is written. No credential,
# settings file or memory store is read or printed.
#
# --uninstall removes only what the manifests record (the Rust binaries or
# symlinks this installer put in place, and any extension copy this installer
# installed) and restores a backed-up Python shim or backed-up foreign
# extension file when one was saved. Your settings file, agent skills, the
# Engram database, Gaia state, the Rust stores and the Python source tree are
# never deleted; the backup directory is retained.
# HELP_END

set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# The binaries of the Rust distribution: the product CLI and its audited
# legacy alias (both built from `rhizoma-cli`) plus the stdio MCP server
# (`rhizoma-mcp`). All three are installed by default into the prefix; the
# only opt-in component is the host extension sync (--extensions), which is
# the only step that writes outside the prefix.
BINARIES="rhiz jai-ctx rhizoma-mcp"
# The ownership marker of the Python-era shims: a file carrying this line was
# written by the Python installer and is backed up, never clobbered silently.
SHIM_MARKER_PREFIX='# rhizoma-launcher:'
# Where the release build lands (cargo honours CARGO_TARGET_DIR).
CARGO_TARGET_DIR="${CARGO_TARGET_DIR:-$REPO_ROOT/target}"
RELEASE_DIR="$CARGO_TARGET_DIR/release"
DOCS_README="$REPO_ROOT/docs/deployment/README.md"
DATA_HOME="${XDG_DATA_HOME:-$HOME/.local/share}"
STATE_DIR="$DATA_HOME/rhizoma2/installer"
MANIFEST="$STATE_DIR/manifest.tsv"
EXT_SRC="$REPO_ROOT/pi/rhizoma"
EXT_MANIFEST="$STATE_DIR/extensions-manifest.tsv"
BACKUP_ROOT="$DATA_HOME/rhizoma2/installer-backups"
DEFAULT_PREFIX="$HOME/.local/bin"

DRY=0
UNINSTALL=0
CHECK=0
NO_BUILD=0
ONLINE=0
EXT=0
PREFIX="$DEFAULT_PREFIX"
PREFIX_FLAG=0

usage_error() { echo "error: $*" >&2; exit 2; }

while [ "$#" -gt 0 ]; do
  case "$1" in
    --dry-run) DRY=1 ;;
    --uninstall) UNINSTALL=1 ;;
    --check) CHECK=1 ;;
    --no-build) NO_BUILD=1 ;;
    --allow-online-fetch) ONLINE=1 ;;
    --extensions|--gentle-shell) EXT=1 ;;
    --prefix)
      [ "$#" -ge 2 ] || usage_error "--prefix requires a directory argument"
      PREFIX="$2"; PREFIX_FLAG=1; shift
      ;;
    --prefix=*)
      PREFIX="${1#--prefix=}"; PREFIX_FLAG=1
      ;;
    -h|--help)
      awk '/^# HELP_BEGIN$/ { show = 1; next } /^# HELP_END$/ { show = 0 } show' \
        "${BASH_SOURCE[0]}" | sed 's/^# \{0,1\}//'
      exit 0
      ;;
    *) usage_error "unknown option: $1" ;;
  esac
  shift
done

if [ "$CHECK" = 1 ] && [ "$UNINSTALL" = 1 ]; then
  usage_error "--check and --uninstall are mutually exclusive"
fi

# Normalise the prefix: expand a leading ~, make it absolute, drop a trailing /.
case "$PREFIX" in
  "~") PREFIX="$HOME" ;;
  "~/"*) PREFIX="$HOME/${PREFIX#\~/}" ;;
esac
case "$PREFIX" in
  /*) ;;
  *) PREFIX="$PWD/$PREFIX" ;;
esac
PREFIX="${PREFIX%/}"
[ -n "$PREFIX" ] || PREFIX="/"

NOW="$(date -u +%Y-%m-%dT%H:%M:%SZ)"

say() { printf '%s\n' "$*"; }

# One counter per action verb of the report format; the summary line ends the run.
created=0
updated=0
unchanged=0
kept=0
removed=0
skipped=0
backed_up=0
restored=0
conflicts=0
failures=0

summary() {
  say ""
  say "summary: created=$created updated=$updated unchanged=$unchanged kept=$kept removed=$removed skipped=$skipped backed-up=$backed_up restored=$restored conflicts=$conflicts"
}

# --- small read-only helpers ---------------------------------------------------

file_hash() {
  # Stable content identity for the manifest: sha256 when a tool exists,
  # POSIX cksum otherwise. Never inspects the content beyond hashing it.
  if [ ! -f "$1" ]; then
    printf 'absent'
    return 0
  fi
  if command -v sha256sum >/dev/null 2>&1; then
    sha256sum "$1" | awk '{print $1}'
  elif command -v shasum >/dev/null 2>&1; then
    shasum -a 256 "$1" | awk '{print $1}'
  elif command -v openssl >/dev/null 2>&1; then
    openssl dgst -sha256 "$1" | awk '{print $NF}'
  else
    cksum "$1" | awk '{print "cksum-" $1 "-" $2}'
  fi
}

short_hash() {
  if [ "$1" = "absent" ] || [ -z "$1" ]; then
    printf 'none'
  else
    printf '%s' "$1" | cut -c1-12
  fi
}

file_kind() {
  # absent | symlink | python-shim | file | other
  if [ -L "$1" ]; then
    printf 'symlink'
  elif [ -f "$1" ]; then
    if grep -q "^${SHIM_MARKER_PREFIX}" "$1" 2>/dev/null; then
      printf 'python-shim'
    else
      printf 'file'
    fi
  elif [ -e "$1" ]; then
    printf 'other'
  else
    printf 'absent'
  fi
}

prefix_on_path() {
  # True when $PREFIX is one of the directories on PATH. The extension
  # (pi/rhizoma/index.ts resolveMcpBinary) resolves the bare name
  # "rhizoma-mcp" through the PATH directories first, so this is what makes
  # the completion summary's "finds rhizoma-mcp on PATH" claim true; when it
  # is false the completion summary must carry explicit remediation instead.
  case ":$PATH:" in
    *":$PREFIX:"*) return 0 ;;
  esac
  return 1
}

workspace_version() {
  # The version the workspace root declares for its members
  # ([workspace.package] version in the root Cargo.toml); empty when the root
  # Cargo.toml is absent or declares none.
  if [ -f "$REPO_ROOT/Cargo.toml" ]; then
    local v
    v="$(sed -n '/^\[workspace\.package\]/,/^\[/s/^version[[:space:]]*=[[:space:]]*"\([^"]*\)".*/\1/p' \
      "$REPO_ROOT/Cargo.toml" | head -1)"
    printf '%s' "$v"
  fi
}

cargo_toml_version() {
  # The version string of one crate's Cargo.toml. A crate that declares no
  # literal version (version.workspace = true) or whose Cargo.toml is absent
  # falls back to the workspace version; when neither resolves, warn loudly
  # instead of silently recording "unknown" in the manifest.
  local v=""
  if [ -f "$1" ]; then
    v="$(sed -n '/^\[package\]/,/^\[/s/^version[[:space:]]*=[[:space:]]*"\([^"]*\)".*/\1/p' \
      "$1" | head -1)"
  fi
  if [ -n "$v" ]; then
    printf '%s' "$v"
    return 0
  fi
  v="$(workspace_version)"
  if [ -n "$v" ]; then
    echo "warning: $1 has no literal [package] version (absent or workspace-inherited) — using the workspace version $v" >&2
    printf '%s' "$v"
    return 0
  fi
  echo "warning: no version resolvable for $1: no literal [package] version and no [workspace.package] version in $REPO_ROOT/Cargo.toml — recording it as unknown" >&2
  printf 'unknown'
}

package_version() {
  # The Rust distribution version shipped by this checkout (rhizoma-cli).
  cargo_toml_version "$REPO_ROOT/rhizoma-cli/Cargo.toml"
}

binary_version() {
  # The version of the crate that builds a given binary name.
  case "$1" in
    rhizoma-mcp) cargo_toml_version "$REPO_ROOT/rhizoma-mcp/Cargo.toml" ;;
    *) cargo_toml_version "$REPO_ROOT/rhizoma-cli/Cargo.toml" ;;
  esac
}

python_suite_version() {
  # The Python suite version still installed alongside (pyproject.toml).
  if [ -f "$REPO_ROOT/pyproject.toml" ]; then
    local v
    v="$(sed -n '/^\[project\]/,/^\[/s/^version[[:space:]]*=[[:space:]]*"\([^"]*\)".*/\1/p' \
      "$REPO_ROOT/pyproject.toml" | head -1)"
    printf '%s' "${v:-unknown}"
  else
    printf 'unknown'
  fi
}

# --- the install manifest ------------------------------------------------------
# Tab-separated records, one per binary this installer installed:
#   install <name> <path> <sha256> <version> <shim-backup-path|-> <installed-at>
# The manifest is the single record of ownership: `--check` reads it and
# `--uninstall` acts only on what it lists.

manifest_entries() {
  if [ -f "$MANIFEST" ]; then
    grep -v '^#' "$MANIFEST" 2>/dev/null || true
  fi
}

manifest_entry() {
  manifest_entries | awk -F'\t' -v n="$1" \
    '$1 == "install" && $2 == n { line = $0 } END { if (line != "") print line }'
}

mfield() { printf '%s\n' "$1" | cut -f"$2"; }

manifest_put() { # name path sha version backup
  [ "$DRY" = 1 ] && return 0
  local tmp="$MANIFEST.tmp.$$"
  mkdir -p "$STATE_DIR"
  {
    printf '# rhizoma-installer-manifest v1\n'
    manifest_entries | awk -F'\t' -v n="$1" '!($1 == "install" && $2 == n)'
    printf 'install\t%s\t%s\t%s\t%s\t%s\t%s\n' "$1" "$2" "$3" "$4" "$5" "$NOW"
  } > "$tmp"
  mv -f "$tmp" "$MANIFEST"
}

manifest_drop() { # name
  [ "$DRY" = 1 ] && return 0
  [ -f "$MANIFEST" ] || return 0
  local tmp="$MANIFEST.tmp.$$"
  mkdir -p "$STATE_DIR"
  {
    printf '# rhizoma-installer-manifest v1\n'
    manifest_entries | awk -F'\t' -v n="$1" '!($1 == "install" && $2 == n)'
  } > "$tmp"
  mv -f "$tmp" "$MANIFEST"
}

# --- extension manifest and sync helpers ---------------------------------------
# Tab-separated extension records, one per installed file:
#   extinstall <host> <relpath> <path> <sha256> <backup-path|-> <installed-at>
# The manifest is the ownership record for the host extension copies: --check
# reads it and --uninstall removes only what it records while the content still
# matches the recorded sha256.

ext_hosts() {
  printf 'pi\t%s\n' "$HOME/.pi/agent/extensions/rhizoma"
  printf 'gentle-shell\t%s\n' "$HOME/.gentle-shell/agent/extensions/rhizoma"
}

ext_host_dir() { # host
  case "$1" in
    pi) printf '%s' "$HOME/.pi/agent/extensions/rhizoma" ;;
    gentle-shell) printf '%s' "$HOME/.gentle-shell/agent/extensions/rhizoma" ;;
    *) return 1 ;;
  esac
}

ext_manifest_entries() {
  if [ -f "$EXT_MANIFEST" ]; then
    grep -v '^#' "$EXT_MANIFEST" 2>/dev/null || true
  fi
}

ext_manifest_entry() { # host relpath
  ext_manifest_entries | awk -F'\t' -v h="$1" -v r="$2" \
    '$1 == "extinstall" && $2 == h && $3 == r { line = $0 } END { if (line != "") print line }'
}

ext_manifest_put() { # host relpath path sha backup
  [ "$DRY" = 1 ] && return 0
  local tmp="$EXT_MANIFEST.tmp.$$"
  mkdir -p "$STATE_DIR"
  {
    printf '# rhizoma-installer-extensions-manifest v1\n'
    ext_manifest_entries | awk -F'\t' -v h="$1" -v r="$2" \
      '!($1 == "extinstall" && $2 == h && $3 == r)'
    printf 'extinstall\t%s\t%s\t%s\t%s\t%s\t%s\n' "$1" "$2" "$3" "$4" "$5" "$NOW"
  } > "$tmp"
  mv -f "$tmp" "$EXT_MANIFEST"
}

ext_manifest_drop() { # host relpath
  [ "$DRY" = 1 ] && return 0
  [ -f "$EXT_MANIFEST" ] || return 0
  local tmp="$EXT_MANIFEST.tmp.$$"
  mkdir -p "$STATE_DIR"
  {
    printf '# rhizoma-installer-extensions-manifest v1\n'
    ext_manifest_entries | awk -F'\t' -v h="$1" -v r="$2" \
      '!($1 == "extinstall" && $2 == h && $3 == r)'
  } > "$tmp"
  mv -f "$tmp" "$EXT_MANIFEST"
}

ext_source_files() {
  [ -d "$EXT_SRC" ] || return 0
  (cd "$EXT_SRC" && find . -type f ! -name '.DS_Store' | LC_ALL=C sort | sed 's|^\./||')
}

ext_plan_action() { # host relpath -> create|unchanged-own|unchanged-foreign|update-own|replace-foreign|conflict
  local host="$1" rel="$2" src="$EXT_SRC/$rel" dir dst entry h src_h
  dir="$(ext_host_dir "$host")"
  dst="$dir/$rel"
  if [ -L "$dst" ]; then printf 'replace-foreign'; return 0; fi
  if [ -e "$dst" ] && [ ! -f "$dst" ]; then printf 'conflict'; return 0; fi
  if [ -f "$dst" ]; then
    src_h="$(file_hash "$src")"
    h="$(file_hash "$dst")"
    entry="$(ext_manifest_entry "$host" "$rel")"
    if [ "$h" = "$src_h" ]; then
      if [ -n "$entry" ] && [ "$(mfield "$entry" 4)" = "$dst" ] && [ "$(mfield "$entry" 5)" = "$h" ]; then
        printf 'unchanged-own'
      else
        printf 'unchanged-foreign'
      fi
    else
      if [ -n "$entry" ] && [ "$(mfield "$entry" 4)" = "$dst" ] && [ "$(mfield "$entry" 5)" = "$h" ]; then
        printf 'update-own'
      else
        printf 'replace-foreign'
      fi
    fi
    return 0
  fi
  printf 'create'
}

backup_extension_file() { # host relpath src
  local host="$1" rel="$2" src="$3" stamp dir dest
  stamp="$(date -u +%Y%m%dT%H%M%SZ)"
  dir="$BACKUP_ROOT/$stamp/extensions/$host"
  dest="$dir/$rel"
  mkdir -p "$(dirname "$dest")"
  cp -pP "$src" "$dest"
  printf '%s' "$dest"
}

install_file_atomic() { # src dst
  local src="$1" dst="$2" tmp
  mkdir -p "$(dirname "$dst")"
  tmp="$dst.rhizoma-tmp.$$"
  if ! cp "$src" "$tmp"; then
    rm -f "$tmp"
    return 1
  fi
  if ! mv -f "$tmp" "$dst"; then
    rm -f "$tmp"
    return 1
  fi
}

ext_preflight() {
  [ -d "$EXT_SRC" ] || {
    echo "error: extension source missing: $EXT_SRC" >&2
    exit 1
  }
  local files conflict_list host dir rel action conflict_path
  files="$(ext_source_files)"
  if [ -z "$files" ]; then
    echo "error: extension source has no files: $EXT_SRC" >&2
    exit 1
  fi
  conflict_list=""
  while IFS=$'\t' read -r host dir; do
    [ -n "$host" ] || continue
    while IFS= read -r rel; do
      [ -n "$rel" ] || continue
      action="$(ext_plan_action "$host" "$rel")"
      if [ "$action" = "conflict" ]; then
        conflict_list="${conflict_list}${dir}/${rel}"$'\n'
      fi
    done <<EOF_FILES
$files
EOF_FILES
  done <<EOF_HOSTS
$(ext_hosts)
EOF_HOSTS
  if [ -n "$conflict_list" ]; then
    while IFS= read -r conflict_path; do
      [ -n "$conflict_path" ] || continue
      say "  conflict $conflict_path (unexpected file type at an extension target — left untouched)"
      conflicts=$((conflicts + 1))
    done <<EOF_CONFLICTS
$conflict_list
EOF_CONFLICTS
    say "  no file was changed: an extension target is not a regular file (move it away and retry)"
    summary
    exit 1
  fi
}

sync_extensions() {
  say ""
  say "extensions : sync $EXT_SRC -> host extension dirs (--extensions)"
  local files host dir rel src dst action entry mbackup h backup
  local e_type e_host e_rel e_path e_sha e_backup e_ts hcur
  files="$(ext_source_files)"
  while IFS=$'\t' read -r host dir; do
    [ -n "$host" ] || continue
    say "host       : $host -> $dir"
    while IFS= read -r rel; do
      [ -n "$rel" ] || continue
      src="$EXT_SRC/$rel"
      dst="$dir/$rel"
      action="$(ext_plan_action "$host" "$rel")"
      entry="$(ext_manifest_entry "$host" "$rel")"
      mbackup="-"
      if [ -n "$entry" ]; then
        mbackup="$(mfield "$entry" 6)"
        [ -n "$mbackup" ] || mbackup="-"
      fi
      case "$action" in
        create)
          if [ "$DRY" = 1 ]; then
            say "  would create $dst (extension file from $src)"
          else
            if ! install_file_atomic "$src" "$dst"; then
              echo "error: could not install extension file $dst from $src" >&2
              exit 1
            fi
            h="$(file_hash "$dst")"
            ext_manifest_put "$host" "$rel" "$dst" "$h" "-"
            say "  created $dst (extension file from $src)"
          fi
          created=$((created + 1))
          ;;
        unchanged-own)
          if [ "$DRY" = 1 ]; then
            say "  would keep $dst (unchanged: installed extension file)"
          else
            say "  unchanged $dst (installed extension file)"
          fi
          unchanged=$((unchanged + 1))
          ;;
        unchanged-foreign)
          if [ "$DRY" = 1 ]; then
            say "  would keep $dst (unchanged: identical to source; not recorded as installer-owned)"
          else
            say "  unchanged $dst (identical to source; not recorded as installer-owned)"
          fi
          unchanged=$((unchanged + 1))
          ;;
        update-own)
          if [ "$DRY" = 1 ]; then
            say "  would update $dst (previous extension file installed by this installer)"
          else
            if ! install_file_atomic "$src" "$dst"; then
              echo "error: could not install extension file $dst from $src" >&2
              exit 1
            fi
            h="$(file_hash "$dst")"
            ext_manifest_put "$host" "$rel" "$dst" "$h" "$mbackup"
            say "  updated $dst (extension file from $src)"
          fi
          updated=$((updated + 1))
          ;;
        replace-foreign)
          if [ "$DRY" = 1 ]; then
            say "  would back up the existing foreign file $dst into $BACKUP_ROOT/<timestamp>/extensions/$host/$rel"
            say "  would update $dst (extension file from $src)"
          else
            if ! backup="$(backup_extension_file "$host" "$rel" "$dst")"; then
              echo "error: could not back up foreign extension file $dst; nothing was changed for it" >&2
              exit 1
            fi
            if ! install_file_atomic "$src" "$dst"; then
              echo "error: could not install extension file $dst from $src" >&2
              exit 1
            fi
            h="$(file_hash "$dst")"
            ext_manifest_put "$host" "$rel" "$dst" "$h" "$backup"
            say "  backed-up $dst -> $backup"
            say "  updated $dst (extension file from $src; the previous foreign file is kept in the backup)"
          fi
          backed_up=$((backed_up + 1))
          updated=$((updated + 1))
          ;;
        *)
          say "  conflict $dst (unexpected state — left untouched)"
          conflicts=$((conflicts + 1))
          ;;
      esac
    done <<EOF_FILES
$files
EOF_FILES

    while IFS=$'\t' read -r e_type e_host e_rel e_path e_sha e_backup e_ts; do
      [ "$e_type" = "extinstall" ] || continue
      [ "$e_host" = "$host" ] || continue
      if printf '%s\n' "$files" | grep -Fxq "$e_rel"; then
        continue
      fi
      [ -n "$e_path" ] || continue
      if [ ! -e "$e_path" ] && [ ! -L "$e_path" ]; then
        if [ "$DRY" = 1 ]; then
          say "  would drop the manifest entry for stale $e_path"
        else
          ext_manifest_drop "$host" "$e_rel"
        fi
        skipped=$((skipped + 1))
        continue
      fi
      if [ -f "$e_path" ] && [ "$(file_hash "$e_path")" = "$e_sha" ]; then
        if [ "$DRY" = 1 ]; then
          say "  would remove stale $e_path (extension file installed by this installer)"
        else
          rm -f "$e_path"
          say "  removed stale $e_path (extension file installed by this installer)"
          ext_manifest_drop "$host" "$e_rel"
        fi
        removed=$((removed + 1))
      else
        say "  kept $e_path (stale source file differs from what this installer installed — left untouched)"
        kept=$((kept + 1))
      fi
    done <<EOF_EXT_ENTRIES
$(ext_manifest_entries)
EOF_EXT_ENTRIES
  done <<EOF_HOSTS
$(ext_hosts)
EOF_HOSTS
}

uninstall_extensions() {
  local entries e_type e_host e_rel e_path e_sha e_backup e_ts kind hcur state_gone backup host dir
  entries="$(ext_manifest_entries)"
  [ -n "$entries" ] || return 0
  say ""
  say "extensions: removing only the extension copies this installer installed (manifest-recorded)"
  say "manifest   : $EXT_MANIFEST"
  while IFS=$'\t' read -r e_type e_host e_rel e_path e_sha e_backup e_ts; do
    [ "$e_type" = "extinstall" ] || continue
    [ -n "$e_path" ] || continue
    backup="$e_backup"
    [ -n "$backup" ] || backup="-"
    kind="$(file_kind "$e_path")"
    state_gone=0
    case "$kind" in
      absent)
        say "  already absent $e_path"
        state_gone=1
        skipped=$((skipped + 1))
        ;;
      file)
        hcur="$(file_hash "$e_path")"
        if [ "$hcur" = "$e_sha" ]; then
          if [ "$DRY" = 1 ]; then
            say "  would remove $e_path (extension file installed by this installer)"
          else
            rm -f "$e_path"
            say "  removed $e_path (extension file installed by this installer)"
          fi
          removed=$((removed + 1))
          state_gone=1
        else
          say "  kept $e_path (content differs from what this installer installed — left untouched)"
          say "        (recorded sha256 $(short_hash "$e_sha"), current $(short_hash "$hcur"))"
          kept=$((kept + 1))
        fi
        ;;
      *)
        say "  kept $e_path (unexpected file type — left untouched)"
        kept=$((kept + 1))
        ;;
    esac
    if [ "$state_gone" = 1 ]; then
      if [ "$backup" != "-" ] && [ -e "$backup" ]; then
        if [ "$DRY" = 1 ]; then
          say "  would restore $backup -> $e_path (backup retained)"
        else
          mkdir -p "$(dirname "$e_path")"
          cp -pP "$backup" "$e_path"
          say "  restored $e_path from $backup (backup retained)"
        fi
        restored=$((restored + 1))
      fi
      if [ "$DRY" = 1 ]; then
        say "  would drop the extension manifest entry for $e_host/$e_rel"
      else
        ext_manifest_drop "$e_host" "$e_rel"
      fi
    fi
  done <<EOF_EXT_ENTRIES
$entries
EOF_EXT_ENTRIES

  while IFS=$'\t' read -r host dir; do
    [ -n "$host" ] || continue
    if [ -d "$dir" ] && [ -z "$(ls -A "$dir" 2>/dev/null)" ]; then
      if [ "$DRY" = 1 ]; then
        say "  would remove empty directory $dir"
      else
        rmdir "$dir" 2>/dev/null || true
        say "  removed empty directory $dir"
      fi
    fi
  done <<EOF_HOSTS
$(ext_hosts)
EOF_HOSTS
}

do_check_extensions() {
  local files host dir rel src dst kind entry h src_h
  local synced=0 missing=0 stale=0 foreign=0 unmanaged=0
  local hs hm hstale hforeign hunmanaged
  files="$(ext_source_files)"
  say "extensions  : pi/rhizoma -> host extension dirs (opt-in: --extensions / --gentle-shell)"
  if [ ! -d "$EXT_SRC" ]; then
    say "  source     : $EXT_SRC (missing)"
  else
    say "  source     : $EXT_SRC (present, $(printf '%s\n' "$files" | grep -c .) files)"
  fi
  while IFS=$'\t' read -r host dir; do
    [ -n "$host" ] || continue
    hs=0; hm=0; hstale=0; hforeign=0; hunmanaged=0
    if [ -z "$files" ]; then
      say "  $host: $dir — missing source files"
      continue
    fi
    while IFS= read -r rel; do
      [ -n "$rel" ] || continue
      src="$EXT_SRC/$rel"
      dst="$dir/$rel"
      entry="$(ext_manifest_entry "$host" "$rel")"
      kind="$(file_kind "$dst")"
      if [ "$kind" = "absent" ]; then
        hm=$((hm + 1)); missing=$((missing + 1))
      elif [ "$kind" = "file" ]; then
        src_h="$(file_hash "$src")"
        h="$(file_hash "$dst")"
        if [ "$h" = "$src_h" ]; then
          if [ -n "$entry" ] && [ "$(mfield "$entry" 4)" = "$dst" ] && [ "$(mfield "$entry" 5)" = "$h" ]; then
            hs=$((hs + 1)); synced=$((synced + 1))
          else
            hunmanaged=$((hunmanaged + 1)); unmanaged=$((unmanaged + 1))
          fi
        else
          if [ -n "$entry" ] && [ "$(mfield "$entry" 4)" = "$dst" ] && [ "$(mfield "$entry" 5)" = "$h" ]; then
            hstale=$((hstale + 1)); stale=$((stale + 1))
          else
            hforeign=$((hforeign + 1)); foreign=$((foreign + 1))
          fi
        fi
      else
        hforeign=$((hforeign + 1)); foreign=$((foreign + 1))
      fi
    done <<EOF_FILES
$files
EOF_FILES
    if [ "$hm" -eq "$(printf '%s\n' "$files" | grep -c .)" ]; then
      printf '  %-12s: %s — not installed\n' "$host" "$dir"
    elif [ "$hstale" -eq 0 ] && [ "$hforeign" -eq 0 ] && [ "$hunmanaged" -eq 0 ] && [ "$hm" -eq 0 ]; then
      printf '  %-12s: %s — installed (in sync: %s files)\n' "$host" "$dir" "$hs"
    else
      printf '  %-12s: %s — DRIFT (synced=%s missing=%s stale=%s foreign=%s unmanaged=%s)\n' \
        "$host" "$dir" "$hs" "$hm" "$hstale" "$hforeign" "$hunmanaged"
    fi
  done <<EOF_HOSTS
$(ext_hosts)
EOF_HOSTS
  say "  files      : synced=$synced missing=$missing stale=$stale foreign=$foreign unmanaged=$unmanaged"
  say "  manifest   : $EXT_MANIFEST ($( [ -f "$EXT_MANIFEST" ] && printf 'present' || printf 'absent' ))"
}

# --- the release build ---------------------------------------------------------

build_release() {
  if [ "$NO_BUILD" = 1 ]; then
    say "build      : skipped (--no-build; installing the existing $RELEASE_DIR binaries)"
    return 0
  fi
  if [ "$DRY" = 1 ]; then
    if [ "$ONLINE" = 1 ]; then
      say "build      : would run cargo build --release --locked (--allow-online-fetch: one-time online fetch)"
    else
      say "build      : would run cargo build --release --offline --locked"
    fi
    return 0
  fi
  if ! command -v cargo >/dev/null 2>&1; then
    echo "error: cargo not found on PATH — the Rust toolchain (MSRV 1.85) is required to build." >&2
    echo "  Either install Rust (https://rustup.rs) and re-run this installer, or run it on a host" >&2
    echo "  that already has target/release binaries and pass --no-build." >&2
    echo "  Offline install details: $DOCS_README (section 'Offline install')." >&2
    exit 1
  fi
  if [ "$ONLINE" = 1 ]; then
    say "build      : cargo build --release --locked (--allow-online-fetch: one-time cache population)"
    if ! (cd "$REPO_ROOT" && cargo build --release --locked); then
      echo "error: cargo build --release --locked failed." >&2
      echo "  See $DOCS_README (section 'Offline install')." >&2
      exit 1
    fi
    say "build      : done — the cargo cache is populated; later runs work offline again"
    return 0
  fi
  say "build      : cargo build --release --offline --locked"
  if ! (cd "$REPO_ROOT" && cargo build --release --offline --locked); then
    echo "error: offline release build failed: 'cargo build --release --offline --locked' did not succeed." >&2
    echo "  Check that Cargo.lock matches the manifests and the offline cache is complete." >&2
    echo "  Fix, one of:" >&2
    echo "    - populate the cache once: ./install.sh --allow-online-fetch" >&2
    echo "    - vendor the crates on a connected host and build against the vendor dir" >&2
    echo "    - or reuse an existing build: ./install.sh --no-build" >&2
    echo "  Details: $DOCS_README (section 'Offline install')." >&2
    exit 1
  fi
  say "build      : done (offline, committed Cargo.lock)"
}

# --- install -------------------------------------------------------------------

plan_action() {
  # Decide what to do with $PREFIX/$name without touching anything:
  # create | replace-shim | replace-symlink | unchanged | chmod | update-own | conflict
  local name="$1" src="$RELEASE_DIR/$name" dst="$PREFIX/$name" kind entry h
  kind="$(file_kind "$dst")"
  case "$kind" in
    absent) printf 'create' ;;
    python-shim) printf 'replace-shim' ;;
    symlink)
      if [ "$(readlink "$dst" 2>/dev/null || true)" = "$src" ]; then
        printf 'unchanged'
      else
        printf 'replace-symlink'
      fi
      ;;
    file)
      if [ -f "$src" ] && cmp -s "$src" "$dst"; then
        if [ -x "$dst" ]; then printf 'unchanged'; else printf 'chmod'; fi
      else
        entry="$(manifest_entry "$name")"
        h="$(file_hash "$dst")"
        if [ -n "$entry" ] && [ "$(mfield "$entry" 3)" = "$dst" ] && [ "$(mfield "$entry" 4)" = "$h" ]; then
          printf 'update-own'
        else
          printf 'conflict'
        fi
      fi
      ;;
    *) printf 'conflict' ;;
  esac
}

backup_existing() {
  # Copy (never move) the existing file or symlink into a timestamped backup
  # directory and print the backup path. Copying keeps a file that is about to
  # be replaced, and preserves a symlink as a symlink.
  local name="$1" src="$2" stamp dir dest
  stamp="$(date -u +%Y%m%dT%H%M%SZ)"
  dir="$BACKUP_ROOT/$stamp"
  if [ -e "$dir" ]; then dir="$BACKUP_ROOT/$stamp-$$"; fi
  dest="$dir/$name"
  mkdir -p "$dir"
  cp -pP "$src" "$dest"
  printf '%s' "$dest"
}

install_binary() {
  # Atomic install: copy into a temp file in the target directory, make it
  # executable, then rename over the destination.
  local src="$1" dst="$2" tmp
  mkdir -p "$(dirname "$dst")"
  tmp="$dst.rhizoma-tmp.$$"
  if ! cp "$src" "$tmp"; then
    rm -f "$tmp"
    return 1
  fi
  if ! chmod 755 "$tmp"; then
    rm -f "$tmp"
    return 1
  fi
  mv -f "$tmp" "$dst"
}

do_install() {
  say "installer  : Rust distribution (rhiz + jai-ctx + rhizoma-mcp)"
  say "repository : $REPO_ROOT"
  say "prefix     : $PREFIX"
  say "release dir: $RELEASE_DIR"
  say "manifest   : $MANIFEST"
  say ""

  build_release

  # The binaries must exist before anything in the prefix is touched.
  local name src dst kind action entry mpath msha mbackup h bversion backup
  local missing=""
  # The binaries this run installs: all of them, unless the rhizoma-mcp skip
  # below narrows the set.
  local install_list="$BINARIES"
  local SKIP_MCP=0
  for name in $BINARIES; do
    [ -f "$RELEASE_DIR/$name" ] || missing="$missing $name"
  done
  if [ -n "$missing" ]; then
    if [ "$DRY" = 1 ] && [ "$NO_BUILD" = 0 ]; then
      say "  note: release binaries not built yet:$missing (the build step would produce them)"
    elif [ "$NO_BUILD" = 1 ] && [ "${missing# }" = "rhizoma-mcp" ]; then
      # A release build that predates rhizoma-mcp must not block the
      # pre-existing binaries: under --no-build the gate stays all-or-nothing
      # for rhiz/jai-ctx, but a missing rhizoma-mcp alone is skipped with a
      # clear warning and recorded in the summary. Nothing stale is ever
      # installed in its place.
      SKIP_MCP=1
      skipped=$((skipped + 1))
      say "  warning: rhizoma-mcp is missing from $RELEASE_DIR — skipping it under"
      say "  --no-build (the existing release build predates it); rhiz and jai-ctx"
      say "  are installed as usual. Any rhizoma-mcp already in the prefix is left"
      say "  untouched; rebuild without --no-build to install a fresh one."
      local keep=""
      for name in $BINARIES; do
        if [ "$name" != "rhizoma-mcp" ]; then
          keep="$keep $name"
        fi
      done
      install_list="${keep# }"
    else
      echo "error: release binary missing:$missing in $RELEASE_DIR" >&2
      echo "  Build them first: cargo build --release --offline --locked (or ./install.sh without --no-build)." >&2
      echo "  Details: $DOCS_README (section 'Offline install')." >&2
      exit 1
    fi
  fi

  # Pre-flight: classify every destination before changing anything, so a
  # conflict leaves the whole prefix byte-identical.
  local conflict_list=""
  for name in $install_list; do
    action="$(plan_action "$name")"
    if [ "$action" = "conflict" ]; then
      conflict_list="$conflict_list $name"
    fi
  done
  if [ -n "$conflict_list" ]; then
    for name in $conflict_list; do
      say "  conflict $PREFIX/$name (exists, is not a Python shim and is not recorded as installed by this installer — left untouched)"
      conflicts=$((conflicts + 1))
    done
    say "  no file was changed: a foreign file sits at an install path (move it away or use --prefix)"
    summary
    exit 1
  fi

  if [ "$EXT" = 1 ]; then
    ext_preflight
  fi

  say "install: $PREFIX"
  for name in $install_list; do
    src="$RELEASE_DIR/$name"
    dst="$PREFIX/$name"
    bversion="$(binary_version "$name")"
    action="$(plan_action "$name")"
    entry="$(manifest_entry "$name")"
    mbackup="-"
    if [ -n "$entry" ]; then
      mbackup="$(mfield "$entry" 6)"
      [ -n "$mbackup" ] || mbackup="-"
    fi
    case "$action" in
      create)
        if [ "$DRY" = 1 ]; then
          say "  would create $dst (Rust binary $name, version $bversion, from $src)"
        else
          if ! install_binary "$src" "$dst"; then
            echo "error: could not install $dst from $src" >&2
            exit 1
          fi
          manifest_put "$name" "$dst" "$(file_hash "$dst")" "$bversion" "$mbackup"
          say "  created $dst (Rust binary $name, version $bversion, from $src)"
        fi
        created=$((created + 1))
        ;;
      replace-shim|replace-symlink)
        kind="$(file_kind "$dst")"
        if [ "$DRY" = 1 ]; then
          say "  would back up the existing $kind $dst into $BACKUP_ROOT/<timestamp>/$name"
          say "  would update $dst -> Rust binary $name (version $bversion)"
        else
          if ! backup="$(backup_existing "$name" "$dst")"; then
            echo "error: could not back up $dst before replacing it; nothing was changed" >&2
            exit 1
          fi
          if ! install_binary "$src" "$dst"; then
            echo "error: could not install $dst from $src" >&2
            exit 1
          fi
          manifest_put "$name" "$dst" "$(file_hash "$dst")" "$bversion" "$backup"
          say "  backed-up $dst -> $backup"
          say "  updated $dst (Rust binary $name, version $bversion; the previous $kind is kept in the backup)"
        fi
        backed_up=$((backed_up + 1))
        updated=$((updated + 1))
        ;;
      unchanged)
        kind="$(file_kind "$dst")"
        if [ "$DRY" = 1 ]; then
          say "  would keep $dst (unchanged: already the Rust binary $name, version $bversion)"
        else
          say "  unchanged $dst (Rust binary $name, version $bversion)"
        fi
        unchanged=$((unchanged + 1))
        if [ "$kind" = "file" ]; then
          h="$(file_hash "$dst")"
        else
          h="$(file_hash "$src")"
        fi
        # Adopt into the manifest when the record is missing, stale or moved,
        # keeping any shim backup already recorded for this name.
        if [ -z "$entry" ] || [ "$(mfield "$entry" 3)" != "$dst" ] \
          || [ "$(mfield "$entry" 4)" != "$h" ] || [ "$(mfield "$entry" 5)" != "$bversion" ]; then
          if [ "$DRY" != 1 ]; then
            manifest_put "$name" "$dst" "$h" "$bversion" "$mbackup"
          fi
        fi
        ;;
      chmod)
        if [ "$DRY" = 1 ]; then
          say "  would make $dst executable (unchanged content: Rust binary $name, version $bversion)"
        else
          chmod 755 "$dst"
          h="$(file_hash "$dst")"
          manifest_put "$name" "$dst" "$h" "$bversion" "$mbackup"
          say "  updated $dst (made executable; Rust binary $name, version $bversion)"
        fi
        updated=$((updated + 1))
        ;;
      update-own)
        if [ "$DRY" = 1 ]; then
          say "  would update $dst (previous Rust binary of this installer -> version $bversion)"
        else
          if ! install_binary "$src" "$dst"; then
            echo "error: could not install $dst from $src" >&2
            exit 1
          fi
          manifest_put "$name" "$dst" "$(file_hash "$dst")" "$bversion" "$mbackup"
          say "  updated $dst (Rust binary $name, version $bversion)"
        fi
        updated=$((updated + 1))
        ;;
      *)
        say "  conflict $dst (unexpected state — left untouched)"
        conflicts=$((conflicts + 1))
        ;;
    esac
  done

  if [ "$EXT" = 1 ]; then
    sync_extensions
  fi

  summary
  if [ "$conflicts" -gt 0 ] || [ "$failures" -gt 0 ]; then
    exit 1
  fi
  local done_binaries="rhiz, jai-ctx, rhizoma-mcp"
  if [ "$SKIP_MCP" = 1 ]; then
    done_binaries="rhiz, jai-ctx"
  fi
  if [ "$EXT" = 1 ]; then
    say ""
    say "done. The Rust binaries ($done_binaries) are installed in $PREFIX"
    say "and the extension is synced to:"
    say "  - $HOME/.pi/agent/extensions/rhizoma"
    say "  - $HOME/.gentle-shell/agent/extensions/rhizoma"
    say "User settings ($HOME/.pi/agent/*.json), agent skills, the Engram DB and Gaia"
    say "state were neither read nor modified by this installer."
    if [ "$SKIP_MCP" = 1 ]; then
      say "rhizoma-mcp was skipped (missing from $RELEASE_DIR under --no-build): the"
      say "extension cannot launch it until you rebuild without --no-build and re-run"
      say "this installer."
    elif prefix_on_path; then
      say "The extension finds rhizoma-mcp on PATH ($PREFIX/rhizoma-mcp); set mcpBinary"
      say "in settings to point it at another binary if needed."
    else
      say "note: $PREFIX is not on your PATH — the extension resolves the bare name"
      say "rhizoma-mcp through the PATH directories (then ~/.local/bin and, when"
      say "repoRoot is set, the repo's target dirs), so it may not find the copy"
      say "installed here. Either add $PREFIX to your PATH or set mcpBinary (or"
      say "RHIZOMA_MCP_BINARY) in settings to $PREFIX/rhizoma-mcp."
    fi
  else
    say ""
    say "done. The Rust binaries ($done_binaries) are installed in $PREFIX."
    if [ "$SKIP_MCP" = 1 ]; then
      say "rhizoma-mcp was skipped (missing from $RELEASE_DIR under --no-build);"
      say "rebuild without --no-build to install it."
    fi
    say "The Python system is untouched and still available: settings, Pi/Gentle Shell"
    say "extensions, agent skills, the Engram DB, Gaia state and $REPO_ROOT/src were"
    say "neither read nor modified by this installer."
  fi
  say ""
  say "Next:"
  say "  - if $PREFIX is not on your PATH, add it"
  say "  - report the installed state at any time with: $0 --check"
  say "  - undo just this install (restores the Python shims) with: $0 --uninstall"
  say "  - Portable: no root needed; doc: $DOCS_README"
}

# --- uninstall -----------------------------------------------------------------

do_uninstall() {
  say "uninstall: removes only the Rust binaries this installer installed (manifest-recorded);"
  say "           everything else — Python shims (restored), settings, extensions, skills,"
  say "           Engram DB, Gaia state, Rust stores, Python source — is kept"
  if [ "$PREFIX_FLAG" = 1 ]; then
    say "  note: --uninstall acts on the paths recorded in $MANIFEST (it does not need --prefix)"
  fi
  say "manifest   : $MANIFEST"
  say ""

  local name entry dst sha backup kind h symlink_target state_gone restore_tmp
  for name in $BINARIES; do
    entry="$(manifest_entry "$name")"
    if [ -z "$entry" ]; then
      dst="$PREFIX/$name"
      if [ -e "$dst" ] || [ -L "$dst" ]; then
        say "  kept $dst (not installed by this installer: no manifest entry — left untouched)"
        kept=$((kept + 1))
      else
        say "  nothing to remove for '$name' (no manifest entry, no file at $dst)"
        skipped=$((skipped + 1))
      fi
      continue
    fi
    dst="$(mfield "$entry" 3)"
    sha="$(mfield "$entry" 4)"
    backup="$(mfield "$entry" 6)"
    [ -n "$backup" ] || backup="-"
    kind="$(file_kind "$dst")"

    case "$kind" in
      absent)
        say "  already absent $dst"
        state_gone=1
        ;;
      python-shim)
        # The Python shim is back in place (restored by hand or by an earlier
        # uninstall): keep it and forget the record so a re-run is clean.
        say "  kept $dst (Python shim, not a Rust binary)"
        kept=$((kept + 1))
        state_gone=1
        ;;
      symlink)
        symlink_target="$(readlink "$dst" 2>/dev/null || true)"
        case "$symlink_target" in
          "$RELEASE_DIR"/*)
            if [ "$DRY" = 1 ]; then
              say "  would remove symlink $dst -> $symlink_target"
            else
              rm -f "$dst"
              say "  removed symlink $dst -> $symlink_target"
            fi
            removed=$((removed + 1))
            state_gone=1
            ;;
          *)
            say "  kept $dst (symlink -> ${symlink_target:-?} does not point at $RELEASE_DIR — not this installer's)"
            kept=$((kept + 1))
            state_gone=0
            ;;
        esac
        ;;
      file)
        h="$(file_hash "$dst")"
        if [ "$h" = "$sha" ]; then
          if [ "$DRY" = 1 ]; then
            say "  would remove $dst (Rust binary installed by this installer)"
          else
            rm -f "$dst"
            say "  removed $dst (Rust binary installed by this installer)"
          fi
          removed=$((removed + 1))
          state_gone=1
        else
          say "  kept $dst (content differs from what this installer installed — left untouched)"
          say "        (recorded sha256 $(short_hash "$sha"), current $(short_hash "$h"))"
          kept=$((kept + 1))
          state_gone=0
        fi
        ;;
      *)
        say "  kept $dst (unexpected file type — left untouched)"
        kept=$((kept + 1))
        state_gone=0
        ;;
    esac

    if [ "$state_gone" = 1 ]; then
      if [ "$backup" != "-" ] && [ -e "$backup" ]; then
        if [ "$DRY" = 1 ]; then
          say "  would restore $backup -> $dst (backup retained)"
        else
          # Atomic restore: copy into a temp file in the target directory, then
          # rename over the destination, so the restored file never appears at
          # the path partially written. cp -pP keeps the backup's mode and
          # timestamps. Renaming to a fresh inode is also the safe pattern for
          # macOS taskgated: an in-place cp over an existing executable leaves
          # the old inode's invalid code-signature registration in place and
          # every exec is then SIGKILLed ("Code Signature Invalid").
          mkdir -p "$(dirname "$dst")"
          restore_tmp="$dst.rhizoma-tmp.$$"
          if ! cp -pP "$backup" "$restore_tmp"; then
            rm -f "$restore_tmp"
            echo "error: could not restore $dst from $backup" >&2
            exit 1
          fi
          if ! mv -f "$restore_tmp" "$dst"; then
            rm -f "$restore_tmp"
            echo "error: could not move the restored file into place at $dst" >&2
            exit 1
          fi
          say "  restored $dst from $backup (backup retained)"
        fi
        restored=$((restored + 1))
      fi
      if [ "$DRY" = 1 ]; then
        say "  would drop the manifest entry for '$name'"
      else
        manifest_drop "$name"
      fi
    fi
  done

  local had_ext=0
  if [ -n "$(ext_manifest_entries)" ]; then
    had_ext=1
  fi
  uninstall_extensions

  say ""
  say "kept user state (never touched by this installer):"
  say "  settings    : $HOME/.pi/agent/rhizoma.json"
  if [ "$had_ext" = 1 ]; then
    say "  extensions  : $HOME/.pi/agent/extensions/rhizoma (installer-owned copies removed above; foreign files kept)"
  else
    say "  extensions  : $HOME/.pi/agent/extensions/rhizoma"
  fi
  say "  skills      : $HOME/.agents/skills"
  say "  Engram DB   : $HOME/.engram/engram.db"
  say "  Gaia state  : $HOME/.local/share/rhizoma"
  say "  Rust stores : $DATA_HOME/rhizoma2"
  say "  Python src  : $REPO_ROOT/src"
  say "  shim backups: $BACKUP_ROOT (retained; delete it yourself if unwanted)"
  summary
  if [ "$conflicts" -gt 0 ] || [ "$failures" -gt 0 ]; then
    exit 1
  fi
  exit 0
}

# --- check ---------------------------------------------------------------------

do_check() {
  say "check: report only — nothing is built, installed, modified or removed"
  say "repository  : $REPO_ROOT"
  say "prefix      : $PREFIX"
  say "release dir : $RELEASE_DIR"
  if [ -f "$MANIFEST" ]; then
    say "manifest    : $MANIFEST (present)"
  else
    say "manifest    : $MANIFEST (absent — nothing recorded as installed by this installer)"
  fi
  local rv pv name dst src kind entry msha mversion h build_h build_state
  local present=0 rust=0 shims=0 foreign=0 missing=0 version desc
  rv="$(package_version)"
  pv="$(python_suite_version)"
  say "versions    : Rust rhizoma-cli $rv (rhizoma-cli/Cargo.toml); Python suite $pv (pyproject.toml)"
  say ""
  for name in $BINARIES; do
    dst="$PREFIX/$name"
    src="$RELEASE_DIR/$name"
    kind="$(file_kind "$dst")"
    entry="$(manifest_entry "$name")"
    msha=""; mversion=""
    if [ -n "$entry" ]; then
      msha="$(mfield "$entry" 4)"
      mversion="$(mfield "$entry" 5)"
    fi
    h="$(file_hash "$dst")"
    build_h="$(file_hash "$src")"
    if [ "$build_h" = "absent" ]; then
      build_state="absent"
    elif [ "$build_h" = "$h" ]; then
      build_state="present, matches the installed file"
    else
      build_state="present, differs from the installed file"
    fi
    case "$kind" in
      absent)
        missing=$((missing + 1))
        version="none"
        desc="missing"
        ;;
      python-shim)
        shims=$((shims + 1))
        present=$((present + 1))
        version="$pv"
        desc="kind=python-shim (the Python suite launcher; still available)"
        ;;
      symlink)
        present=$((present + 1))
        version="unknown"
        case "$(readlink "$dst" 2>/dev/null || true)" in
          "$RELEASE_DIR"/*) rust=$((rust + 1)); desc="kind=symlink -> $(readlink "$dst") (Rust binary)" ;;
          *) foreign=$((foreign + 1)); desc="kind=symlink -> $(readlink "$dst" 2>/dev/null || printf '?') (foreign)" ;;
        esac
        ;;
      file)
        present=$((present + 1))
        if [ -n "$msha" ] && [ "$msha" = "$h" ]; then
          rust=$((rust + 1))
          version="$mversion"
          desc="kind=rust-binary (installed by this installer)"
        elif [ "$build_h" != "absent" ] && [ "$build_h" = "$h" ]; then
          rust=$((rust + 1))
          version="$(binary_version "$name")"
          desc="kind=rust-binary (matches the current release build)"
        else
          foreign=$((foreign + 1))
          version="unknown"
          desc="kind=file (not a Python shim and not recorded by this installer)"
        fi
        ;;
      *)
        foreign=$((foreign + 1))
        present=$((present + 1))
        version="unknown"
        desc="kind=other (unexpected file type)"
        ;;
    esac
    printf '  %-8s %s\n' "$name:" "$dst"
    printf '           %s, version=%s, sha256=%s\n' "$desc" "$version" "$(short_hash "$h")"
    printf '           release build: %s (sha256=%s)\n' "$build_state" "$(short_hash "$build_h")"
  done
  say ""
  say "summary: present=$present rust=$rust shims=$shims foreign=$foreign missing=$missing manifest=$( [ -f "$MANIFEST" ] && printf 'present' || printf 'absent' ) conflicts=$conflicts"
  say ""
  do_check_extensions
  exit 0
}

# --- dispatch ------------------------------------------------------------------

if [ "$CHECK" = 1 ]; then
  do_check
fi
if [ "$UNINSTALL" = 1 ]; then
  do_uninstall
fi
do_install
