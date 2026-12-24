"""Flat shim: ``mcp_guardrail`` moved to ``rhizoma.surfaces.mcp_guardrail`` (T2/S2, slice 4).

Re-exports the whole module so every existing ``import mcp_guardrail`` /
``from mcp_guardrail import ...`` keeps working, unchanged.
"""

from rhizoma.surfaces import mcp_guardrail as _mcp_guardrail_impl

# Reproduce the old flat module's entire namespace -- the public names and the
# private ones other modules reach across the boundary (some public names are
# bound outside ``__all__``, and private helpers are imported by other
# modules) -- so no name is silently dropped. Dunder attributes stay the
# shim's own.
for _name in dir(_mcp_guardrail_impl):
    if not _name.startswith("__"):
        globals()[_name] = getattr(_mcp_guardrail_impl, _name)

# The moved module defines no ``__all__``: its full public surface is
# enumerated explicitly so ``from mcp_guardrail import *`` binds exactly the names
# it bound before the move.
__all__ = [
    "Any", "Dict", "EXCERPT_LIMIT", "List", "MODES", "Mapping",
    "NEUTRALIZED_TOKEN", "RULE_CONTROL_CHARS", "RULE_CREDENTIAL",
    "RULE_EXFILTRATION", "RULE_FENCE_BREAKOUT", "RULE_INSTRUCTION_OVERRIDE",
    "RULE_ROLE_MARKER", "STRIP_TOKEN", "Tuple", "WRAPPER_CLOSE", "WRAPPER_OPEN",
    "guard_result", "re", "sanitize", "scan",
]