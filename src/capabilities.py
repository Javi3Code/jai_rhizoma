"""Flat shim: ``capabilities`` moved to ``rhizoma.core.capabilities`` (T2/S2, slice 2).

Re-exports the whole module so every existing ``import capabilities`` /
``from capabilities import ...`` keeps working, unchanged.
"""

from rhizoma.core import capabilities as _capabilities_impl

# Reproduce the old flat module's entire namespace -- the public names and the
# private ones other modules reach across the boundary (some public names are
# bound outside ``__all__``, and private helpers are imported by other
# modules) -- so no name is silently dropped. Dunder attributes stay the
# shim's own.
for _name in dir(_capabilities_impl):
    if not _name.startswith("__"):
        globals()[_name] = getattr(_capabilities_impl, _name)

# The moved module defines no ``__all__``: its full public surface is
# enumerated explicitly so ``from capabilities import *`` binds exactly the names
# it bound before the move.
__all__ = [
    "AGENT_SETTINGS_DIR", "Any", "CANDIDATE_EXPANSION_CAPABILITY",
    "CANDIDATE_EXPANSION_DEFAULT", "CANDIDATE_EXPANSION_ENV_CHAIN",
    "CANDIDATE_EXPANSION_SETTINGS_KEY", "CAPABILITY_SUBSUMES",
    "CATALOG_VERSION", "CONTRACT_KIND", "CapabilitiesError", "Dict",
    "GLOBAL_SETTINGS_FILES", "LOCAL_ONLY_CAPABILITY",
    "LOCAL_ONLY_ENV_CHAIN", "LOCAL_ONLY_SETTINGS_KEY",
    "LOCAL_ONLY_TRUTHY", "List", "MODEL_PLACEMENT_CAPABILITY",
    "MODEL_PLACEMENT_DEFAULT", "MODEL_PLACEMENT_ENV_CHAIN",
    "MODEL_PLACEMENT_SETTINGS_KEY", "MODEL_PLACEMENT_SUBSUMES",
    "Mapping", "OUTPUT_GUARDRAIL_CAPABILITY",
    "OUTPUT_GUARDRAIL_DEFAULT", "OUTPUT_GUARDRAIL_ENV_CHAIN",
    "OUTPUT_GUARDRAIL_SETTINGS_KEY", "Optional",
    "SETTINGS_OVERRIDE_ENV", "SETTINGS_OVERRIDE_LEGACY_ENV",
    "SWITCH_OFF", "SWITCH_ON", "TOOL_DENY_ENV", "TOOL_ORDER",
    "TOOL_SETTINGS_KEYS", "TOOL_SWITCHES", "TOOL_SWITCHES_LEGACY",
    "Tuple", "WORKSPACE_ENV", "WORKSPACE_FILE_NAME",
    "canonical_catalog_description", "contract_fingerprint",
    "denied_tool_names", "enabled_tool_names", "hashlib",
    "is_candidate_expansion_enabled", "is_model_placement_enabled",
    "is_output_guardrail_enabled", "is_tool_enabled", "json", "os",
    "resolve_candidate_expansion", "resolve_model_placement",
    "resolve_output_guardrail", "resolve_report", "resolve_tool",
    "resolve_workspace", "sys"
]
