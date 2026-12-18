"""Enforce the repository packaging rule for every shipped src/ module.

Spec: odd/tasks/audit-improvements.md, T19 (S16 "ligero, optimizado y
probado") and the repo hard rule: every module shipped from ``src/`` must be
registered in ``pyproject.toml`` ``[tool.setuptools] py-modules``, and the
zero-dependency contract (``dependencies = []``) must never drift.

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


def test_every_src_module_is_registered_in_py_modules():
    """Every .py file directly under src/ (except __init__.py) is a py-module."""
    src_dir = os.path.join(REPO, "src")
    on_disk = {
        os.path.splitext(name)[0]
        for name in os.listdir(src_dir)
        if name.endswith(".py") and name != "__init__.py"
    }
    registered = set(_pyproject()["tool"]["setuptools"]["py-modules"])
    missing = sorted(on_disk - registered)
    assert not missing, (
        f"src/ modules missing from pyproject py-modules: {missing}; "
        "an installed package would omit them"
    )


def test_py_modules_contains_no_stale_entries():
    """No registered module may point at a file that no longer exists."""
    src_dir = os.path.join(REPO, "src")
    on_disk = {
        os.path.splitext(name)[0]
        for name in os.listdir(src_dir)
        if name.endswith(".py") and name != "__init__.py"
    }
    stale = sorted(set(_pyproject()["tool"]["setuptools"]["py-modules"]) - on_disk)
    assert not stale, f"py-modules entries without a src file: {stale}"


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
    """The T1 rebrand pin: the renamed modules must ship with the wheel."""
    modules = _pyproject()["tool"]["setuptools"]["py-modules"]
    for module in ("rhizoma_core", "rhizoma", "rhizoma_cli"):
        assert module in modules, f"{module} must be a py-module"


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
