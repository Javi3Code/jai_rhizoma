"""Enforce the repository packaging rule for every shipped src/ module.

Spec: odd/tasks/audit-improvements.md, T19 (S16 "ligero, optimizado y
probado") and the repo hard rule: every module shipped from ``src/`` must be
registered in ``pyproject.toml`` ``[tool.setuptools]`` — inside a directory
declared in ``packages`` or listed in ``py-modules`` (recursive form since the
package architecture, odd/tasks/comment-quality-and-package-architecture.md,
T2/S2) — and the zero-dependency contract (``dependencies = []``) must never
drift.

The defect this pins: ``src/provider_config.py`` ships and is imported by the
retrieval path, but was never listed in ``py-modules``, so an installed wheel
would omit it while the tests kept passing against the source tree.
"""

import os
import tomllib

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _pyproject():
    with open(os.path.join(REPO, "pyproject.toml"), "rb") as fh:
        return tomllib.load(fh)


def _setuptools_config():
    return _pyproject()["tool"]["setuptools"]


def _walk_src_modules():
    """Every .py under src/ (recursively) as a dotted module path.

    ``src/pkg/mod.py`` is ``pkg.mod``; ``src/pkg/__init__.py`` is ``pkg``
    itself. ``__pycache__`` is skipped.
    """
    src_dir = os.path.join(REPO, "src")
    modules = []
    for root, dirs, files in os.walk(src_dir):
        dirs[:] = [d for d in dirs if d != "__pycache__"]
        for name in sorted(files):
            if not name.endswith(".py"):
                continue
            rel = os.path.relpath(os.path.join(root, name), src_dir)
            parts = list(os.path.splitext(rel)[0].split(os.sep))
            if parts[-1] == "__init__":
                parts = parts[:-1]
                if not parts:
                    continue  # src/__init__.py itself: not a shippable module
            modules.append(".".join(parts))
    return modules


def test_every_src_module_is_registered_in_packages_or_py_modules():
    """Every .py under src/ is inside a declared package or a py-module.

    The recursive form of the old flat rule (T2/S2, slice 1): a module counts
    as registered when it lives under a directory declared in ``packages``
    (``src/rhizoma/facade.py`` -> package ``rhizoma``) or when its own dotted
    name is listed in ``py-modules``. Anything else would be omitted from an
    installed wheel while the tests kept passing against the source tree.
    """
    cfg = _setuptools_config()
    packages = set(cfg.get("packages", []))
    py_modules = set(cfg.get("py-modules", []))
    unregistered = []
    for module in _walk_src_modules():
        parts = module.split(".")
        # A declared package is the module its own ``__init__.py`` defines, so
        # the prefix check runs through the full module name.
        inside_package = any(
            ".".join(parts[:i]) in packages for i in range(1, len(parts) + 1)
        )
        if inside_package or module in py_modules:
            continue
        unregistered.append(module)
    assert not unregistered, (
        f"src/ modules missing from pyproject packages/py-modules: "
        f"{sorted(unregistered)}; an installed package would omit them"
    )


def test_py_modules_contains_no_stale_entries():
    """No registered py-module may point at a file that no longer exists."""
    src_dir = os.path.join(REPO, "src")
    stale = [
        module
        for module in _setuptools_config()["py-modules"]
        if not os.path.isfile(os.path.join(src_dir, module + ".py"))
    ]
    assert not stale, f"py-modules entries without a src file: {stale}"


def test_py_modules_has_no_duplicate_entries():
    """The py-modules list must not double-list a module (T2/S2, slice 1).

    The list historically double-listed ``jai_context_retrieval`` and
    ``jai_cli``; duplicates are noise in the packaging contract and are
    flagged here so the list stays a set.
    """
    py_modules = _setuptools_config()["py-modules"]
    duplicates = sorted({m for m in py_modules if py_modules.count(m) > 1})
    assert not duplicates, f"py-modules lists these modules more than once: {duplicates}"


def test_provider_config_is_shipped_by_the_package():
    """The specific regression: provider_config must be installable."""
    assert "provider_config" in _pyproject()["tool"]["setuptools"]["py-modules"]


def test_metamemory_is_shipped_by_the_package():
    """The T32 pin: the metamemory module must be installable with the wheel."""
    assert "metamemory" in _pyproject()["tool"]["setuptools"]["py-modules"]


def test_memory_prospective_is_shipped_by_the_package():
    """The T33 pin: the prospective memory module must be installable with the wheel."""
    assert "memory_prospective" in _pyproject()["tool"]["setuptools"]["py-modules"]


def test_memory_procedural_is_shipped_by_the_package():
    """The T34 pin: the procedural memory module must be installable with the wheel."""
    assert "memory_procedural" in _pyproject()["tool"]["setuptools"]["py-modules"]


def test_memory_retention_is_shipped_by_the_package():
    """The T35 pin: the retention memory module must be installable with the wheel."""
    assert "memory_retention" in _pyproject()["tool"]["setuptools"]["py-modules"]


def test_memory_activation_is_shipped_by_the_package():
    """The T36 pin: the spreading-activation module must be installable with the wheel."""
    assert "memory_activation" in _pyproject()["tool"]["setuptools"]["py-modules"]


def test_memory_schema_is_shipped_by_the_package():
    """The T37 pin: the schema/generalization module must be installable with the wheel."""
    assert "memory_schema" in _pyproject()["tool"]["setuptools"]["py-modules"]


def test_memory_transactive_is_shipped_by_the_package():
    """The T38 pin: the transactive memory module must be installable with the wheel."""
    assert "memory_transactive" in _pyproject()["tool"]["setuptools"]["py-modules"]


def test_memory_view_export_is_shipped_by_the_package():
    """The T44 pin: the memory-view exporter module must be installable."""
    assert "memory_view_export" in _pyproject()["tool"]["setuptools"]["py-modules"]


def test_memory_scope_guard_is_shipped_by_the_package():
    """The T48 pin: the opt-in scope-enforcement guard must be installable."""
    assert "memory_scope_guard" in _pyproject()["tool"]["setuptools"]["py-modules"]


def test_memory_envelope_is_shipped_by_the_package():
    """The T49 pin: the A2A portable memory envelope must be installable."""
    assert "memory_envelope" in _pyproject()["tool"]["setuptools"]["py-modules"]


def test_memory_backup_is_shipped_by_the_package():
    """The T50 pin: the backup/restore + sidecar migration module must be installable."""
    assert "memory_backup" in _pyproject()["tool"]["setuptools"]["py-modules"]


def test_cache_maintenance_is_shipped_by_the_package():
    """The U3 pin: the opt-in cache maintenance module must be installable."""
    assert "cache_maintenance" in _pyproject()["tool"]["setuptools"]["py-modules"]


def test_legacy_cli_shim_is_shipped_by_the_package():
    """The T1 rebrand pin: the legacy ``jai_cli`` shim stays installable."""
    assert "jai_cli" in _pyproject()["tool"]["setuptools"]["py-modules"]


def test_rhizoma_cli_is_shipped_by_the_package():
    """The T1 rebrand pin: the renamed CLI module must be installable."""
    assert "rhizoma_cli" in _pyproject()["tool"]["setuptools"]["py-modules"]


def test_rebrand_core_modules_are_shipped_by_the_package():
    """The T1 rebrand pin: the renamed modules must ship with the wheel.

    Since the package architecture (T2/S2, slice 1) the ``rhizoma`` facade is
    the ``rhizoma`` package (``packages``), not a flat py-module; the pin
    follows what it asserts — the facade ships — to the new declaration.
    """
    cfg = _setuptools_config()
    assert "rhizoma" in cfg.get("packages", []), "rhizoma must be a declared package"
    for module in ("rhizoma_core", "rhizoma_cli"):
        assert module in cfg["py-modules"], f"{module} must be a py-module"


def test_legacy_rebrand_shims_are_shipped_by_the_package():
    """The T1 rebrand pin: the three legacy shims stay installable (S4)."""
    modules = _pyproject()["tool"]["setuptools"]["py-modules"]
    for shim in ("smart_retrieval", "jai_context_retrieval", "jai_cli"):
        assert shim in modules, f"legacy shim {shim} must stay importable"


def test_distribution_is_named_rhizoma():
    """The T1 rebrand pin: the wheel installs as ``rhizoma``."""
    assert _pyproject()["project"]["name"] == "rhizoma"


def test_description_carries_the_rhizoma_brand_line():
    """The T1 rebrand pin: the description opens with the brand tagline."""
    description = _pyproject()["project"]["description"]
    assert description.startswith("Rhizoma:"), description
    assert "the root network that remembers" in description


def test_rhiz_and_legacy_console_scripts_are_declared():
    """The T1 rebrand pin: ``rhiz`` is the console script, ``jai-ctx`` the
    legacy alias; both point at the renamed CLI module's ``main``."""
    scripts = _pyproject()["project"].get("scripts", {})
    assert scripts.get("rhiz") == "rhizoma_cli:main"
    assert scripts.get("jai-ctx") == "rhizoma_cli:main"


def test_keyword_index_is_shipped_by_the_package():
    """The P3b pin: the exact keyword inverted index must be installable."""
    assert "keyword_index" in _pyproject()["tool"]["setuptools"]["py-modules"]


def test_dependencies_stay_empty():
    """The zero-dependency contract is unchanged."""
    assert _pyproject()["project"]["dependencies"] == []
