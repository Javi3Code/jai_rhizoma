"""capabilities — the single capability resolver for Rhizoma.

Spec: ``odd/tasks/product-evolution.md``, E7 (S15, S17, S23, S7). Every
capability is declared once and resolved once: this module owns the catalogue
(the six published tools plus the capability switches the shipped surfaces
already read), the switch tables, and the resolution chain, so the MCP server,
the settings bridge and the CLI all read one decision instead of each
restating it.

The resolution chain for one workspace, first layer that decides wins:

1. **environment** — ``RHIZOMA_*`` > legacy ``JAI_CTX_*`` (the shipped chains
   per switch; no ``NAN_*`` spelling exists for a capability switch).
2. **workspace settings** — ``.rhizoma.json``, found by walking up from the
   given directory to the nearest one, so a subdirectory inherits its
   parent's rule (S17 absorbed).
3. **global settings** — the file chain ``~/.pi/agent/rhizoma.json`` → legacy
   ``~/.pi/agent/jai-context-retrieval.json`` → legacy
   ``~/.pi/agent/smart-retrieval.json`` (the shipped extension's chain,
   first existing file wins), with the ``RHIZOMA_SETTINGS`` override (legacy
   ``SMART_RETRIEVAL_SETTINGS``) replacing the whole chain when set.

Precedence: environment beats workspace, workspace beats global. A missing
file is not an error; a malformed JSON file is a loud, documented error
naming the path (``CapabilitiesError``).

The catalogue: the six published tools (``smart_search``, ``find_related``,
``build_context``, ``prospective_due``, ``transactive_who_knows``,
``schema_derive``), each with one environment variable
(``RHIZOMA_ENABLE_<UPPER_SNAKE>``, the legacy ``JAI_CTX_ENABLE_<UPPER_SNAKE>``
spelling kept for the two tools that shipped with one and never invented for
the rest) and one settings key (``enable<CamelCase>``, the same key in the
workspace and global files), plus the ``local_only`` capability switch the
shipped provider guard already reads (``RHIZOMA_LOCAL_ONLY`` >
``JAI_CTX_LOCAL_ONLY``, settings key ``localOnly``), plus the
``candidate_expansion`` capability switch (product-evolution E3b, S13/S15):
the opt-in semantic candidate expansion the MCP ``smart_search`` tool and
``rhiz search`` read, on the environment head ``RHIZOMA_CANDIDATE_EXPANSION``
and the settings key ``candidateExpansion``. It is a capability switch, not a
published tool, and its default is OFF -- the catalogue's first
off-by-default capability whose enabling changes retrieval output (``local_only``'s off is the shipped guard status quo, not a feature default).
plus the ``model_placement`` capability switch (product-evolution E12, S21):
the optional model-backed placement planner the deterministic placement
planner falls back to, on the environment head ``RHIZOMA_MODEL_PLACEMENT``
and the settings key ``modelPlacement``. It is a capability switch, not a
published tool, and its default is OFF -- the second capability whose default
is off (after ``candidate_expansion``). plus the ``output_guardrail``
capability switch (product-evolution E13, S23(f)): the stdlib output guardrail
the MCP server runs over a tool result's untrusted text when it is on, on the
environment head ``RHIZOMA_OUTPUT_GUARDRAIL`` and the settings key
``outputGuardrail``. It is a capability switch, not a published tool, and its
default is OFF -- the third capability whose default is off (after
``candidate_expansion`` and ``model_placement``): a host that never configures
it keeps today's MCP output byte for byte. A capability entry may declare
``subsumes`` (S21): the pieces an active planner replaces; the model planner
declares it subsumes the deterministic placement rules it replaces, and every
entry in the report carries the additive ``subsumes`` list (empty when none).
The opt-in keyword index
has no shipped switch (a constructor flag only) and is deliberately absent.
Every
tool defaults to enabled; ``local_only`` defaults to off, exactly as shipped.

The shipped rules are kept rule for rule:

* a typo (an unrecognised value for a tool switch) is reported on stderr
  naming the variable and the accepted spellings, and the tool stays enabled —
  a typo never hides a tool;
* ``local_only`` keeps its shipped asymmetry: only truthy values turn it on,
  every other value is off, and nothing ever warns about it;
* ``candidate_expansion`` states the third rule (E3b): a typo on any layer --
  an unrecognised environment value or a non-boolean settings value -- is
  reported on stderr naming the variable/key and the accepted spellings, and
  the capability resolves to its documented default, which for it is off;
* ``null`` and an absent key are absence, not a decision.

Per-session narrowing: ``RHIZOMA_TOOL_DENY`` (comma-separated tool names)
removes tools for this process only and never edits any stored rule; an
unknown name in the list is a documented warning, not a crash.

Inert by default (S7): importing this module resolves nothing and writes
nothing; the catalogue is pure data and every read happens inside an explicit
call. Stdlib only.

Public API (signatures pinned by ``tests/test_capabilities.py``)
----------------------------------------------------------------

    enabled_tool_names(workspace=None, env=None) -> List[str]
        (a) The enabled tool names for one workspace, in declaration order,
        with the per-session narrowing applied.
    resolve_report(workspace=None, env=None) -> Dict[str, Any]
        (b) The full resolution report: ``workspace_root``,
        ``files_considered`` (resolution order, with which existed),
        ``capabilities`` (``{name, kind, enabled, source, source_path}``,
        sorted by name, ``source`` in global|workspace|env|session|default),
        ``denied``, ``tools_published`` (declaration order) and ``offline``.
    resolve_tool(name, workspace=None, env=None) -> Tuple[bool, str, Optional[str]]
        The stored-rule decision for one tool: ``(enabled, source,
        source_path)`` — the per-session narrowing is not part of it.
    is_tool_enabled(name, workspace=None, env=None) -> bool
        The stored-rule decision as a boolean.
    resolve_candidate_expansion(workspace=None, env=None) -> Tuple[bool, str, Optional[str]]
        The stored-rule decision for the ``candidate_expansion`` capability
        switch (product-evolution E3b): ``(enabled, source, source_path)``,
        the same shape as ``resolve_tool``.
    is_candidate_expansion_enabled(workspace=None, env=None) -> bool
        The ``candidate_expansion`` stored-rule decision as a boolean.
    resolve_model_placement(workspace=None, env=None) -> Tuple[bool, str, Optional[str]]
        The stored-rule decision for the ``model_placement`` capability switch
        (product-evolution E12): ``(enabled, source, source_path)``, the same
        shape as ``resolve_tool``.
    is_model_placement_enabled(workspace=None, env=None) -> bool
        The ``model_placement`` stored-rule decision as a boolean.
    resolve_output_guardrail(workspace=None, env=None) -> Tuple[bool, str, Optional[str]]
        The stored-rule decision for the ``output_guardrail`` capability switch
        (product-evolution E13): ``(enabled, source, source_path)``, the same
        shape as ``resolve_tool``.
    is_output_guardrail_enabled(workspace=None, env=None) -> bool
        The ``output_guardrail`` stored-rule decision as a boolean.
    resolve_workspace(env=None) -> str
        The workspace this process serves: ``RHIZOMA_WORKSPACE`` (expanded,
        absolute) when set, else the process working directory.
    denied_tool_names(env=None) -> List[str]
        The recognized session-denied tool names, in order of appearance.
    contract_fingerprint() -> str
        sha256 hexdigest over the canonical catalogue description — see
        ``canonical_catalog_description``.
    canonical_catalog_description() -> Dict[str, Any]
        The exact canonical input ``contract_fingerprint`` hashes:
        ``json.dumps(description, sort_keys=True,
        separators=(",", ":")).encode("utf-8")``. It covers the catalogue
        version, every tool with its env head, legacy spelling and settings
        key, the ``local_only`` chain, and the accepted switch spellings, so
        any change to the declaration changes the fingerprint.
    class CapabilitiesError(ValueError)
        The loud, documented configuration error (a malformed settings file),
        naming the path. A ``ValueError``, so every surface that already
        refuses a ValueError refuses this too.
"""

import hashlib
import json
import os
import sys
from typing import Any, Dict, List, Mapping, Optional, Tuple

# --- the declared surface names (the single source of truth) -----------------

#: The envelope kind the CLI readout and this module share.
CONTRACT_KIND = "rhizoma.capabilities"

#: The catalogue version: part of the contract fingerprint's canonical input.
CATALOG_VERSION = "rhizoma.capabilities/1"

#: The workspace override the MCP server and hosts use; unset, the process
#: working directory is the workspace (the host spawns the server in the
#: project directory).
WORKSPACE_ENV = "RHIZOMA_WORKSPACE"

#: The per-session narrowing: comma-separated tool names, this process only.
TOOL_DENY_ENV = "RHIZOMA_TOOL_DENY"

#: The settings-file overrides, head first (legacy ``SMART_RETRIEVAL_SETTINGS``
#: keeps working behind the new one, S4).
SETTINGS_OVERRIDE_ENV = "RHIZOMA_SETTINGS"
SETTINGS_OVERRIDE_LEGACY_ENV = "SMART_RETRIEVAL_SETTINGS"

#: The global chain's directory (under the caller's home) and files, in the
#: shipped extension's order: new name first, legacy names as fallbacks.
AGENT_SETTINGS_DIR = os.path.join(".pi", "agent")
GLOBAL_SETTINGS_FILES: Tuple[str, ...] = (
    "rhizoma.json",
    "jai-context-retrieval.json",
    "smart-retrieval.json",
)

#: The workspace settings file, inherited by subdirectories (the nearest one
#: above the workspace wins).
WORKSPACE_FILE_NAME = ".rhizoma.json"

# Declaration order, which is also the order a client sees.
TOOL_ORDER: Tuple[str, ...] = (
    "smart_search",
    "find_related",
    "build_context",
    "prospective_due",
    "transactive_who_knows",
    "schema_derive",
)

#: One environment variable per tool, named after it.
TOOL_SWITCHES: Dict[str, str] = {
    "smart_search": "RHIZOMA_ENABLE_SMART_SEARCH",
    "find_related": "RHIZOMA_ENABLE_FIND_RELATED",
    "build_context": "RHIZOMA_ENABLE_BUILD_CONTEXT",
    "prospective_due": "RHIZOMA_ENABLE_PROSPECTIVE_DUE",
    "transactive_who_knows": "RHIZOMA_ENABLE_TRANSACTIVE_WHO_KNOWS",
    "schema_derive": "RHIZOMA_ENABLE_SCHEMA_DERIVE",
}

#: The legacy spellings, consulted when the Rhizoma head is absent or blank
#: (T1, S4). Exactly the two shipped entries: the four newer tools never had a
#: pre-rename spelling, so none is invented.
TOOL_SWITCHES_LEGACY: Dict[str, str] = {
    "smart_search": "JAI_CTX_ENABLE_SMART_SEARCH",
    "find_related": "JAI_CTX_ENABLE_FIND_RELATED",
}

#: The settings key behind each variable — the same key in the workspace and
#: the global file — so one error can name the surface the reader has in hand.
TOOL_SETTINGS_KEYS: Dict[str, str] = {
    "smart_search": "enableSmartSearch",
    "find_related": "enableFindRelated",
    "build_context": "enableBuildContext",
    "prospective_due": "enableProspectiveDue",
    "transactive_who_knows": "enableTransactiveWhoKnows",
    "schema_derive": "enableSchemaDerive",
}

# What a tool switch accepts: the text the settings bridge prints for a
# boolean, plus the spellings a shell profile tends to carry.
SWITCH_ON = frozenset({"1", "true", "yes", "on"})
SWITCH_OFF = frozenset({"0", "false", "no", "off"})

# The one capability switch the shipped surfaces already read: the local-only
# guard (S9). Its chain and its truthy spellings are the shipped ones
# (``provider_config.resolve_local_only``), field for field.
LOCAL_ONLY_CAPABILITY = "local_only"
LOCAL_ONLY_ENV_CHAIN: Tuple[str, ...] = ("RHIZOMA_LOCAL_ONLY", "JAI_CTX_LOCAL_ONLY")
LOCAL_ONLY_SETTINGS_KEY = "localOnly"
LOCAL_ONLY_TRUTHY = frozenset({"1", "true", "yes", "on"})

# The candidate-expansion capability switch (product-evolution E3b, S13/S15):
# the opt-in semantic candidate expansion the MCP ``smart_search`` tool and
# ``rhiz search`` read. It is a capability switch, not a published tool, and
# the first capability whose documented default is off in the sense that
# enabling it changes retrieval output (``local_only`` also resolves off by
# default, but its off state is the shipped guard status quo, not a feature
# default). A new knob invents no legacy spelling (the E7 rule): the chain is
# the new head alone.
CANDIDATE_EXPANSION_CAPABILITY = "candidate_expansion"
CANDIDATE_EXPANSION_ENV_CHAIN: Tuple[str, ...] = ("RHIZOMA_CANDIDATE_EXPANSION",)
CANDIDATE_EXPANSION_SETTINGS_KEY = "candidateExpansion"
CANDIDATE_EXPANSION_DEFAULT = False

# The model-placement capability switch (product-evolution E12, S21): the
# optional model-backed placement planner ``memory_placement_model`` runs when
# it is on and a completion callable was supplied. It is a capability switch,
# not a published tool, and the second capability whose documented default is
# off (after ``candidate_expansion``): a host that never configures it keeps
# the deterministic planner byte for byte. A new knob invents no legacy
# spelling (the E7 rule): the chain is the new head alone.
MODEL_PLACEMENT_CAPABILITY = "model_placement"
MODEL_PLACEMENT_ENV_CHAIN: Tuple[str, ...] = ("RHIZOMA_MODEL_PLACEMENT",)
MODEL_PLACEMENT_SETTINGS_KEY = "modelPlacement"
MODEL_PLACEMENT_DEFAULT = False

# The output-guardrail capability switch (product-evolution E13, S23(f)): the
# stdlib output guardrail the MCP server runs over a tool result's untrusted
# text when it is on. It is a capability switch, not a published tool, and the
# third capability whose documented default is off (after ``candidate_expansion``
# and ``model_placement``): a host that never configures it keeps today's output
# byte for byte. A new knob invents no legacy spelling (the E7 rule): the chain
# is the new head alone.
OUTPUT_GUARDRAIL_CAPABILITY = "output_guardrail"
OUTPUT_GUARDRAIL_ENV_CHAIN: Tuple[str, ...] = ("RHIZOMA_OUTPUT_GUARDRAIL",)
OUTPUT_GUARDRAIL_SETTINGS_KEY = "outputGuardrail"
OUTPUT_GUARDRAIL_DEFAULT = False

# The manifest-declared subsumption (S21/E12): a capability entry may declare
# the pieces it replaces when active. The model planner declares it subsumes
# the deterministic placement decision procedures it replaces -- the exact
# shipped rule tokens the deterministic planner's provenance carries
# (``src/memory_placement.py``): the reflection pass, the schema gist
# derivation and the retention classification. Only real, shipped tokens; no
# invented name. Never a permission grant: the router still only reports what
# is offered, and subsumption changes nothing about what is published.
MODEL_PLACEMENT_SUBSUMES: Tuple[str, ...] = (
    "memory_reflection.reflect",
    "memory_schema.derive_schemas",
    "memory_retention.classify_retention",
)
CAPABILITY_SUBSUMES: Dict[str, Tuple[str, ...]] = {
    MODEL_PLACEMENT_CAPABILITY: MODEL_PLACEMENT_SUBSUMES,
}


class CapabilitiesError(ValueError):
    """A loud, documented configuration error: a malformed settings file,
    naming the path. Absence is never an error; malformedness always is."""


# --- the layers ----------------------------------------------------------------


def _home_dir(source: Mapping[str, str]) -> str:
    """The home the global chain reads under: the mapping's ``HOME`` when the
    caller's environment carries one, else the process home."""
    raw = source.get("HOME")
    if raw is not None and str(raw).strip():
        return str(raw).strip()
    return os.path.expanduser("~")


def _global_paths(source: Mapping[str, str]) -> List[str]:
    """The global file chain, in resolution order. An override replaces the
    whole chain; otherwise the shipped three-file chain, first existing wins."""
    for name in (SETTINGS_OVERRIDE_ENV, SETTINGS_OVERRIDE_LEGACY_ENV):
        raw = source.get(name)
        if raw is not None and str(raw).strip():
            return [os.path.expanduser(str(raw).strip())]
    agent_dir = os.path.join(_home_dir(source), AGENT_SETTINGS_DIR)
    return [os.path.join(agent_dir, name) for name in GLOBAL_SETTINGS_FILES]


def _load_settings(path: str) -> Optional[Dict[str, Any]]:
    """The JSON object at *path*, or ``None`` when the file is absent.

    A malformed file is the loud, documented error: it raises
    ``CapabilitiesError`` naming the path, never a silent default.
    """
    if not os.path.isfile(path):
        return None
    try:
        with open(path, "r", encoding="utf-8") as handle:
            data = json.load(handle)
    except (json.JSONDecodeError, UnicodeDecodeError, OSError) as exc:
        raise CapabilitiesError(
            f"malformed capabilities settings file {path!r}: {exc}"
        ) from None
    if not isinstance(data, dict):
        raise CapabilitiesError(
            f"malformed capabilities settings file {path!r}: expected a JSON "
            f"object, got {type(data).__name__}"
        )
    return data


def _workspace_walk(workspace_dir: str) -> List[Tuple[str, bool]]:
    """``(path, existed)`` from the workspace directory up to the root,
    stopping at the first existing ``.rhizoma.json``: the nearest one wins, so
    a subdirectory inherits its parent's rule (S17 absorbed)."""
    walk: List[Tuple[str, bool]] = []
    current = os.path.abspath(workspace_dir)
    while True:
        candidate = os.path.join(current, WORKSPACE_FILE_NAME)
        existed = os.path.isfile(candidate)
        walk.append((candidate, existed))
        if existed:
            return walk
        parent = os.path.dirname(current)
        if parent == current:
            return walk
        current = parent


def resolve_workspace(env=None):
    """The workspace this process serves: ``RHIZOMA_WORKSPACE`` (expanded,
    absolute) when set, else the process working directory.

    The host spawns the MCP server in the project directory, so the working
    directory is the workspace; the override exists for tests and hosts that
    serve another workspace.
    """
    source = os.environ if env is None else env
    raw = source.get(WORKSPACE_ENV)
    if raw is not None and str(raw).strip():
        return os.path.abspath(os.path.expanduser(str(raw).strip()))
    return os.getcwd()


def _workspace_dir(workspace: Optional[str], source: Mapping[str, str]) -> str:
    """The directory to resolve from: the caller's, else ``resolve_workspace``.
    A blank argument is absence, not a decision."""
    if workspace is not None and str(workspace).strip():
        return os.path.abspath(os.path.expanduser(str(workspace)))
    return resolve_workspace(source)


def _load_layers(
    workspace: Optional[str], source: Mapping[str, str]
) -> Tuple[str, Optional[Dict[str, Any]], Optional[str], Optional[Dict[str, Any]], Optional[str], List[Dict[str, Any]]]:
    """Load both settings layers once: ``(workspace_dir, global_data,
    global_path, workspace_data, workspace_path, files_considered)``.

    The global chain resolves to the first existing file (later files are
    never read); the workspace walk stops at the nearest existing
    ``.rhizoma.json``. ``files_considered`` lists every path considered, in
    resolution order (global chain first), with which existed.
    """
    global_paths = _global_paths(source)
    considered: List[Dict[str, Any]] = [
        {"path": path, "kind": "global", "existed": os.path.isfile(path)}
        for path in global_paths
    ]
    global_data: Optional[Dict[str, Any]] = None
    global_path: Optional[str] = None
    for path in global_paths:
        data = _load_settings(path)
        if data is not None:
            global_data, global_path = data, path
            break

    workspace_dir = _workspace_dir(workspace, source)
    walk = _workspace_walk(workspace_dir)
    considered.extend(
        {"path": path, "kind": "workspace", "existed": existed}
        for path, existed in walk
    )
    workspace_data: Optional[Dict[str, Any]] = None
    workspace_path: Optional[str] = None
    for path, existed in walk:
        if existed:
            workspace_data = _load_settings(path)
            workspace_path = path
            break
    return (
        workspace_dir,
        global_data,
        global_path,
        workspace_data,
        workspace_path,
        considered,
    )


def _warn(message: str) -> None:
    """One stderr warning, flushed: the shipped style for a reported typo."""
    sys.stderr.write(f"WARNING: {message}\n")
    sys.stderr.flush()


def _resolve_switch(
    name: str,
    source: Mapping[str, str],
    workspace_data: Optional[Dict[str, Any]],
    workspace_path: Optional[str],
    global_data: Optional[Dict[str, Any]],
    global_path: Optional[str],
) -> Tuple[bool, str, Optional[str]]:
    """The stored-rule decision for one tool switch: ``(enabled, source,
    source_path)``.

    Environment head, then the legacy spelling (when the tool has one), then
    the workspace file, then the global file, then the default. Blank and
    absent fall through; a set-but-unrecognised value is a typo: it is named
    on stderr and the tool stays enabled (the shipped rule — a typo that
    silently hid a tool would be the one failure the user cannot see).
    """
    head = TOOL_SWITCHES[name]
    legacy = TOOL_SWITCHES_LEGACY.get(name)
    for variable in (head, legacy):
        if variable is None:
            continue
        raw = source.get(variable)
        if raw is None or not str(raw).strip():
            continue
        value = str(raw).strip().lower()
        if value in SWITCH_ON:
            return True, "env", variable
        if value in SWITCH_OFF:
            return False, "env", variable
        _warn(
            f"{variable}={raw!r} is not a switch; expected one of "
            f"{', '.join(sorted(SWITCH_ON | SWITCH_OFF))}. "
            f"Keeping {name} enabled."
        )
        return True, "env", variable

    key = TOOL_SETTINGS_KEYS[name]
    for data, path, label in (
        (workspace_data, workspace_path, "workspace"),
        (global_data, global_path, "global"),
    ):
        if data is None or key not in data or data[key] is None:
            continue
        value = data[key]
        if isinstance(value, bool):
            return value, label, path
        _warn(
            f"{key} in {path} is not a boolean; expected true or false "
            f"(JSON). Keeping {name} enabled."
        )
        return True, label, path
    return True, "default", None


def _resolve_local_only(
    source: Mapping[str, str],
    workspace_data: Optional[Dict[str, Any]],
    workspace_path: Optional[str],
    global_data: Optional[Dict[str, Any]],
    global_path: Optional[str],
) -> Tuple[bool, str, Optional[str]]:
    """The stored-rule decision for the ``local_only`` capability switch.

    The shipped asymmetry stays: only truthy values turn the guard on, every
    other value is off, and nothing ever warns — an interactive or MCP caller
    must not break on a mistyped variable (``provider_config.resolve_local_only``).
    """
    for variable in LOCAL_ONLY_ENV_CHAIN:
        raw = source.get(variable)
        if raw is None or not str(raw).strip():
            continue
        return raw.strip().lower() in LOCAL_ONLY_TRUTHY, "env", variable
    for data, path, label in (
        (workspace_data, workspace_path, "workspace"),
        (global_data, global_path, "global"),
    ):
        if data is None or LOCAL_ONLY_SETTINGS_KEY not in data or data[LOCAL_ONLY_SETTINGS_KEY] is None:
            continue
        value = data[LOCAL_ONLY_SETTINGS_KEY]
        if isinstance(value, bool):
            return value, label, path
        if isinstance(value, str):
            return value.strip().lower() in LOCAL_ONLY_TRUTHY, label, path
        return False, label, path
    return False, "default", None


def _resolve_candidate_expansion(
    source: Mapping[str, str],
    workspace_data: Optional[Dict[str, Any]],
    workspace_path: Optional[str],
    global_data: Optional[Dict[str, Any]],
    global_path: Optional[str],
) -> Tuple[bool, str, Optional[str]]:
    """The stored-rule decision for the ``candidate_expansion`` switch.

    The third rule, stated here once (E3b): a typo on any layer -- an
    unrecognised environment value or a non-boolean settings value -- is
    reported on stderr naming the variable/key and the accepted spellings,
    and the capability resolves to its documented default, which for this
    switch is OFF. Tools keep the shipped rule (a typo never hides a tool);
    ``local_only`` keeps its shipped asymmetry (never warns). ``null`` and an
    absent key are absence, not a decision, like every switch here.
    """
    default_state = "on" if CANDIDATE_EXPANSION_DEFAULT else "off"
    for variable in CANDIDATE_EXPANSION_ENV_CHAIN:
        raw = source.get(variable)
        if raw is None or not str(raw).strip():
            continue
        value = str(raw).strip().lower()
        if value in SWITCH_ON:
            return True, "env", variable
        if value in SWITCH_OFF:
            return False, "env", variable
        _warn(
            f"{variable}={raw!r} is not a switch; expected one of "
            f"{', '.join(sorted(SWITCH_ON | SWITCH_OFF))}. "
            f"Keeping {CANDIDATE_EXPANSION_CAPABILITY} {default_state} "
            "(its documented default)."
        )
        return CANDIDATE_EXPANSION_DEFAULT, "env", variable

    key = CANDIDATE_EXPANSION_SETTINGS_KEY
    for data, path, label in (
        (workspace_data, workspace_path, "workspace"),
        (global_data, global_path, "global"),
    ):
        if data is None or key not in data or data[key] is None:
            continue
        value = data[key]
        if isinstance(value, bool):
            return value, label, path
        _warn(
            f"{key} in {path} is not a boolean; expected true or false "
            f"(JSON). Keeping {CANDIDATE_EXPANSION_CAPABILITY} {default_state} "
            "(its documented default)."
        )
        return CANDIDATE_EXPANSION_DEFAULT, label, path
    return CANDIDATE_EXPANSION_DEFAULT, "default", None


def _resolve_model_placement(
    source: Mapping[str, str],
    workspace_data: Optional[Dict[str, Any]],
    workspace_path: Optional[str],
    global_data: Optional[Dict[str, Any]],
    global_path: Optional[str],
) -> Tuple[bool, str, Optional[str]]:
    """The stored-rule decision for the ``model_placement`` switch.

    The same rule ``candidate_expansion`` states (E3b), applied to the second
    off-by-default capability switch (E12, S21): a typo on any layer -- an
    unrecognised environment value or a non-boolean settings value -- is
    reported on stderr naming the variable/key and the accepted spellings,
    and the capability resolves to its documented default, which for this
    switch is OFF. Tools keep the shipped rule (a typo never hides a tool);
    ``local_only`` keeps its shipped asymmetry (never warns). ``null`` and an
    absent key are absence, not a decision, like every switch here.
    """
    default_state = "on" if MODEL_PLACEMENT_DEFAULT else "off"
    for variable in MODEL_PLACEMENT_ENV_CHAIN:
        raw = source.get(variable)
        if raw is None or not str(raw).strip():
            continue
        value = str(raw).strip().lower()
        if value in SWITCH_ON:
            return True, "env", variable
        if value in SWITCH_OFF:
            return False, "env", variable
        _warn(
            f"{variable}={raw!r} is not a switch; expected one of "
            f"{', '.join(sorted(SWITCH_ON | SWITCH_OFF))}. "
            f"Keeping {MODEL_PLACEMENT_CAPABILITY} {default_state} "
            "(its documented default)."
        )
        return MODEL_PLACEMENT_DEFAULT, "env", variable

    key = MODEL_PLACEMENT_SETTINGS_KEY
    for data, path, label in (
        (workspace_data, workspace_path, "workspace"),
        (global_data, global_path, "global"),
    ):
        if data is None or key not in data or data[key] is None:
            continue
        value = data[key]
        if isinstance(value, bool):
            return value, label, path
        _warn(
            f"{key} in {path} is not a boolean; expected true or false "
            f"(JSON). Keeping {MODEL_PLACEMENT_CAPABILITY} {default_state} "
            "(its documented default)."
        )
        return MODEL_PLACEMENT_DEFAULT, label, path
    return MODEL_PLACEMENT_DEFAULT, "default", None


def _resolve_output_guardrail(
    source: Mapping[str, str],
    workspace_data: Optional[Dict[str, Any]],
    workspace_path: Optional[str],
    global_data: Optional[Dict[str, Any]],
    global_path: Optional[str],
) -> Tuple[bool, str, Optional[str]]:
    """The stored-rule decision for the ``output_guardrail`` switch.

    The same rule ``candidate_expansion`` and ``model_placement`` state (E3b /
    E12), applied to the third off-by-default capability switch (E13, S23(f)):
    a typo on any layer -- an unrecognised environment value or a non-boolean
    settings value -- is reported on stderr naming the variable/key and the
    accepted spellings, and the capability resolves to its documented default,
    which for this switch is OFF. Tools keep the shipped rule (a typo never
    hides a tool); ``local_only`` keeps its shipped asymmetry (never warns).
    ``null`` and an absent key are absence, not a decision, like every switch
    here.
    """
    default_state = "on" if OUTPUT_GUARDRAIL_DEFAULT else "off"
    for variable in OUTPUT_GUARDRAIL_ENV_CHAIN:
        raw = source.get(variable)
        if raw is None or not str(raw).strip():
            continue
        value = str(raw).strip().lower()
        if value in SWITCH_ON:
            return True, "env", variable
        if value in SWITCH_OFF:
            return False, "env", variable
        _warn(
            f"{variable}={raw!r} is not a switch; expected one of "
            f"{', '.join(sorted(SWITCH_ON | SWITCH_OFF))}. "
            f"Keeping {OUTPUT_GUARDRAIL_CAPABILITY} {default_state} "
            "(its documented default)."
        )
        return OUTPUT_GUARDRAIL_DEFAULT, "env", variable

    key = OUTPUT_GUARDRAIL_SETTINGS_KEY
    for data, path, label in (
        (workspace_data, workspace_path, "workspace"),
        (global_data, global_path, "global"),
    ):
        if data is None or key not in data or data[key] is None:
            continue
        value = data[key]
        if isinstance(value, bool):
            return value, label, path
        _warn(
            f"{key} in {path} is not a boolean; expected true or false "
            f"(JSON). Keeping {OUTPUT_GUARDRAIL_CAPABILITY} {default_state} "
            "(its documented default)."
        )
        return OUTPUT_GUARDRAIL_DEFAULT, label, path
    return OUTPUT_GUARDRAIL_DEFAULT, "default", None


# --- the public resolution ------------------------------------------------------


def resolve_tool(name, workspace=None, env=None):
    """The stored-rule decision for one tool: ``(enabled, source,
    source_path)``.

    ``source`` is one of ``global``/``workspace``/``env``/``default``;
    ``source_path`` is the deciding file's path, the deciding environment
    variable's name, or ``None``. The per-session narrowing is not part of
    this decision — see ``enabled_tool_names`` and ``denied_tool_names``.
    """
    if name not in TOOL_ORDER:
        raise ValueError(
            f"unknown tool {name!r}; expected one of {', '.join(TOOL_ORDER)}"
        )
    source = os.environ if env is None else env
    (
        _workspace_dir_,
        global_data,
        global_path,
        workspace_data,
        workspace_path,
        _considered,
    ) = _load_layers(workspace, source)
    return _resolve_switch(
        name, source, workspace_data, workspace_path, global_data, global_path
    )


def is_tool_enabled(name, workspace=None, env=None):
    """The stored-rule decision for one tool as a boolean."""
    return resolve_tool(name, workspace=workspace, env=env)[0]


def resolve_candidate_expansion(workspace=None, env=None):
    """The stored-rule decision for the ``candidate_expansion`` capability
    switch (product-evolution E3b): ``(enabled, source, source_path)``.

    The same shape as ``resolve_tool``: ``source`` is one of
    ``global``/``workspace``/``env``/``default``, and ``source_path`` is the
    deciding file's path, the deciding environment variable's name, or
    ``None``. The documented default is off: a host that never configures the
    switch keeps today's retrieval.
    """
    source = os.environ if env is None else env
    (
        _workspace_dir_,
        global_data,
        global_path,
        workspace_data,
        workspace_path,
        _considered,
    ) = _load_layers(workspace, source)
    return _resolve_candidate_expansion(
        source, workspace_data, workspace_path, global_data, global_path
    )


def is_candidate_expansion_enabled(workspace=None, env=None):
    """The ``candidate_expansion`` stored-rule decision as a boolean."""
    return resolve_candidate_expansion(workspace=workspace, env=env)[0]


def resolve_model_placement(workspace=None, env=None):
    """The stored-rule decision for the ``model_placement`` capability switch
    (product-evolution E12): ``(enabled, source, source_path)``.

    The same shape as ``resolve_tool``: ``source`` is one of
    ``global``/``workspace``/``env``/``default``, and ``source_path`` is the
    deciding file's path, the deciding environment variable's name, or
    ``None``. The documented default is off: a host that never configures the
    switch keeps the deterministic placement planner byte for byte.
    """
    source = os.environ if env is None else env
    (
        _workspace_dir_,
        global_data,
        global_path,
        workspace_data,
        workspace_path,
        _considered,
    ) = _load_layers(workspace, source)
    return _resolve_model_placement(
        source, workspace_data, workspace_path, global_data, global_path
    )


def is_model_placement_enabled(workspace=None, env=None):
    """The ``model_placement`` stored-rule decision as a boolean."""
    return resolve_model_placement(workspace=workspace, env=env)[0]


def resolve_output_guardrail(workspace=None, env=None):
    """The stored-rule decision for the ``output_guardrail`` capability switch
    (product-evolution E13): ``(enabled, source, source_path)``.

    The same shape as ``resolve_tool``: ``source`` is one of
    ``global``/``workspace``/``env``/``default``, and ``source_path`` is the
    deciding file's path, the deciding environment variable's name, or
    ``None``. The documented default is off: a host that never configures the
    switch keeps today's MCP output byte for byte.
    """
    source = os.environ if env is None else env
    (
        _workspace_dir_,
        global_data,
        global_path,
        workspace_data,
        workspace_path,
        _considered,
    ) = _load_layers(workspace, source)
    return _resolve_output_guardrail(
        source, workspace_data, workspace_path, global_data, global_path
    )


def is_output_guardrail_enabled(workspace=None, env=None):
    """The ``output_guardrail`` stored-rule decision as a boolean."""
    return resolve_output_guardrail(workspace=workspace, env=env)[0]


def denied_tool_names(env=None):
    """The recognized session-denied tool names, in order of appearance.

    ``RHIZOMA_TOOL_DENY`` is comma-separated; an unknown name is a documented
    warning, not a crash, and never takes effect. Blank or unset is absence:
    no narrowing. The narrowing never edits any stored rule.
    """
    source = os.environ if env is None else env
    raw = source.get(TOOL_DENY_ENV)
    if raw is None or not str(raw).strip():
        return []
    denied: List[str] = []
    for part in str(raw).split(","):
        name = part.strip()
        if not name:
            continue
        if name not in TOOL_ORDER:
            _warn(
                f"{TOOL_DENY_ENV} contains unknown tool {name!r}; ignoring it. "
                f"Known tools: {', '.join(TOOL_ORDER)}."
            )
            continue
        if name not in denied:
            denied.append(name)
    return denied


def resolve_report(workspace=None, env=None):
    """The full resolution report for one workspace.

    Shape (pinned by ``tests/test_capabilities.py``):

    * ``workspace_root`` — the directory resolved from (the caller's, else
      ``resolve_workspace``).
    * ``files_considered`` — every settings path considered, in resolution
      order (the global chain first, then the workspace walk), each
      ``{path, kind, existed}``.
    * ``capabilities`` — one entry per catalogue item, sorted by name:
      ``{name, kind, enabled, source, source_path}``, ``kind`` in
      ``tool``/``capability``, ``source`` in
      ``global``/``workspace``/``env``/``session``/``default``. A tool entry
      reports the effective state: a session-denied tool is disabled with
      ``source="session"`` when the narrowing is what decided it, and keeps
      its stored decision's source when the stored rule already disabled it.
      The ``local_only`` entry reports the resolved switch state (``enabled``
      is true when the guard is on; the default is off). The
      ``candidate_expansion`` entry reports the resolved capability-switch
      state (the default is off, and the entry sorts before ``local_only``).
    * ``denied`` — the recognized session-denied tool names.
    * ``tools_published`` — the enabled tool names in declaration order,
      after the narrowing.
    * ``offline`` — the resolved ``local_only`` state.
    """
    source = os.environ if env is None else env
    (
        workspace_dir,
        global_data,
        global_path,
        workspace_data,
        workspace_path,
        considered,
    ) = _load_layers(workspace, source)
    denied = denied_tool_names(source)

    entries: List[Dict[str, Any]] = []
    stored: Dict[str, Tuple[bool, str, Optional[str]]] = {}
    for name in TOOL_ORDER:
        decision = _resolve_switch(
            name, source, workspace_data, workspace_path, global_data, global_path
        )
        stored[name] = decision
        enabled, src, src_path = decision
        if name in denied:
            if enabled:
                # The narrowing is what decided: this process does not serve
                # it, and the stored rule said nothing about it.
                src, src_path = "session", TOOL_DENY_ENV
            enabled = False
        entries.append(
            {
                "name": name,
                "kind": "tool",
                "enabled": enabled,
                "source": src,
                "source_path": src_path,
                "subsumes": list(CAPABILITY_SUBSUMES.get(name, ())),
            }
        )
    local_enabled, local_src, local_path = _resolve_local_only(
        source, workspace_data, workspace_path, global_data, global_path
    )
    entries.append(
        {
            "name": LOCAL_ONLY_CAPABILITY,
            "kind": "capability",
            "enabled": local_enabled,
            "source": local_src,
            "source_path": local_path,
            "subsumes": list(CAPABILITY_SUBSUMES.get(LOCAL_ONLY_CAPABILITY, ())),
        }
    )
    expansion_enabled, expansion_src, expansion_path = _resolve_candidate_expansion(
        source, workspace_data, workspace_path, global_data, global_path
    )
    entries.append(
        {
            "name": CANDIDATE_EXPANSION_CAPABILITY,
            "kind": "capability",
            "enabled": expansion_enabled,
            "source": expansion_src,
            "source_path": expansion_path,
            "subsumes": list(CAPABILITY_SUBSUMES.get(CANDIDATE_EXPANSION_CAPABILITY, ())),
        }
    )
    model_enabled, model_src, model_path = _resolve_model_placement(
        source, workspace_data, workspace_path, global_data, global_path
    )
    entries.append(
        {
            "name": MODEL_PLACEMENT_CAPABILITY,
            "kind": "capability",
            "enabled": model_enabled,
            "source": model_src,
            "source_path": model_path,
            "subsumes": list(CAPABILITY_SUBSUMES.get(MODEL_PLACEMENT_CAPABILITY, ())),
        }
    )
    guardrail_enabled, guardrail_src, guardrail_path = _resolve_output_guardrail(
        source, workspace_data, workspace_path, global_data, global_path
    )
    entries.append(
        {
            "name": OUTPUT_GUARDRAIL_CAPABILITY,
            "kind": "capability",
            "enabled": guardrail_enabled,
            "source": guardrail_src,
            "source_path": guardrail_path,
            "subsumes": list(CAPABILITY_SUBSUMES.get(OUTPUT_GUARDRAIL_CAPABILITY, ())),
        }
    )
    entries.sort(key=lambda entry: entry["name"])
    tools_published = [
        name for name in TOOL_ORDER if stored[name][0] and name not in denied
    ]
    return {
        "workspace_root": workspace_dir,
        "files_considered": considered,
        "capabilities": entries,
        "denied": denied,
        "tools_published": tools_published,
        "offline": local_enabled,
    }


def enabled_tool_names(workspace=None, env=None):
    """The enabled tool names for one workspace, in declaration order.

    The single caller question (a): what does this configuration publish for
    this workspace, with the per-session narrowing applied?
    """
    source = os.environ if env is None else env
    report = resolve_report(workspace=workspace, env=source)
    return list(report["tools_published"])


# --- the contract fingerprint ----------------------------------------------------


def canonical_catalog_description() -> Dict[str, Any]:
    """The exact canonical input ``contract_fingerprint`` hashes.

    ``contract_fingerprint()`` is the sha256 hexdigest of
    ``json.dumps(canonical_catalog_description(), sort_keys=True,
    separators=(",", ":")).encode("utf-8")``. The description covers the
    catalogue version and kind, the declaration order, every tool with its
    env head, legacy spelling and settings key, the ``local_only`` chain and
    default, and the accepted switch spellings — so any change to the
    declaration changes the fingerprint, and an unchanged catalogue keeps a
    stable one across runs and processes.
    """
    return {
        "version": CATALOG_VERSION,
        "kind": CONTRACT_KIND,
        "tool_order": list(TOOL_ORDER),
        "tools": [
            {
                "name": name,
                "env": TOOL_SWITCHES[name],
                "legacy_env": TOOL_SWITCHES_LEGACY.get(name),
                "settings_key": TOOL_SETTINGS_KEYS[name],
            }
            for name in TOOL_ORDER
        ],
        "capabilities": [
            {
                "name": LOCAL_ONLY_CAPABILITY,
                "kind": "capability",
                "env_chain": list(LOCAL_ONLY_ENV_CHAIN),
                "settings_key": LOCAL_ONLY_SETTINGS_KEY,
                "default": False,
                "subsumes": list(CAPABILITY_SUBSUMES.get(LOCAL_ONLY_CAPABILITY, ())),
            },
            {
                "name": CANDIDATE_EXPANSION_CAPABILITY,
                "kind": "capability",
                "env_chain": list(CANDIDATE_EXPANSION_ENV_CHAIN),
                "settings_key": CANDIDATE_EXPANSION_SETTINGS_KEY,
                "default": CANDIDATE_EXPANSION_DEFAULT,
                "subsumes": list(CAPABILITY_SUBSUMES.get(CANDIDATE_EXPANSION_CAPABILITY, ())),
            },
            {
                "name": MODEL_PLACEMENT_CAPABILITY,
                "kind": "capability",
                "env_chain": list(MODEL_PLACEMENT_ENV_CHAIN),
                "settings_key": MODEL_PLACEMENT_SETTINGS_KEY,
                "default": MODEL_PLACEMENT_DEFAULT,
                "subsumes": list(CAPABILITY_SUBSUMES.get(MODEL_PLACEMENT_CAPABILITY, ())),
            },
            {
                "name": OUTPUT_GUARDRAIL_CAPABILITY,
                "kind": "capability",
                "env_chain": list(OUTPUT_GUARDRAIL_ENV_CHAIN),
                "settings_key": OUTPUT_GUARDRAIL_SETTINGS_KEY,
                "default": OUTPUT_GUARDRAIL_DEFAULT,
                "subsumes": list(CAPABILITY_SUBSUMES.get(OUTPUT_GUARDRAIL_CAPABILITY, ())),
            },
        ],
        "switch_spellings": {
            "on": sorted(SWITCH_ON),
            "off": sorted(SWITCH_OFF),
        },
    }


def contract_fingerprint():
    """The sha256 hexdigest over the canonical catalogue description
    (``canonical_catalog_description``), stable for an unchanged catalogue."""
    payload = json.dumps(
        canonical_catalog_description(), sort_keys=True, separators=(",", ":")
    ).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()