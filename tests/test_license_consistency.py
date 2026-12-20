"""Pin the license coherence across every distribution point (audit 2026-12, S1).

Spec: odd/tasks/audit-2026-12.md, T1 (S1 "las licencias qeu dquede claro qeu
es la de apache 2.0 + NC"). Every distribution point must name the license
coherently: ``LICENSE`` (``Apache 2.0-NC License``,
``SPDX-License-Identifier: LicenseRef-Apache-2.0-NC``), ``pyproject.toml``
(``LicenseRef-Apache-2.0-NC``), ``README.md`` badge and License section, and
``gpui-memory-view/Cargo.toml`` (``license-file = "../LICENSE"``). No shipped
source file may claim a different license.

The defect this pins: ``src/neo4j_port.py`` still claimed "This repository is
MIT" while the license is Apache 2.0-NC, so the audit found the LICENSE file,
the package manifest and the badge disagreeing with shipped source.
"""

import os
import re
import tomllib

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

SPDX_LINE = "SPDX-License-Identifier: LicenseRef-Apache-2.0-NC"
LICENSE_TEXT = "LicenseRef-Apache-2.0-NC"


def _read(*parts):
    with open(os.path.join(REPO, *parts), "r", encoding="utf-8") as fh:
        return fh.read()


def test_license_file_declares_the_apache_2_0_nc_identifier():
    """The LICENSE file itself names Apache 2.0-NC and carries its SPDX line."""
    license_text = _read("LICENSE")
    assert "Apache 2.0-NC License" in license_text
    assert SPDX_LINE in license_text


def test_pyproject_license_text_matches_the_license_spdx():
    """pyproject.toml must declare exactly the SPDX identifier from LICENSE."""
    license_text = _read("LICENSE")
    spdx = re.search(r"SPDX-License-Identifier:\s*(\S+)", license_text).group(1)
    with open(os.path.join(REPO, "pyproject.toml"), "rb") as fh:
        pyproject = tomllib.load(fh)
    assert pyproject["project"]["license"] == {"text": spdx}
    assert spdx == LICENSE_TEXT


def test_readme_names_the_same_license():
    """README badge and License section must name Apache 2.0-NC."""
    readme = _read("README.md")
    assert "Apache 2.0-NC" in readme
    assert LICENSE_TEXT in readme
    assert "## License" in readme


def test_no_src_file_claims_mit():
    """No shipped src/ module may claim the repository is MIT.

    Legitimate MITNC-1.0 credit lines (the exclusion the Apache 2.0-NC license
    follows by The Shop) are not claims and stay allowed.
    """
    src_dir = os.path.join(REPO, "src")
    claim = re.compile(
        r"this (?:repository|project) is MIT\b"
        r"|(?:licensed|released|covered) under (?:the )?MIT license\b"
        r"|\bMIT[- ]licensed\b",
        re.IGNORECASE,
    )
    offenders = []
    for name in sorted(os.listdir(src_dir)):
        if not name.endswith(".py"):
            continue
        for lineno, line in enumerate(_read("src", name).splitlines(), 1):
            if "MITNC-1.0" in line:
                continue  # legitimate credit, not a claim
            if claim.search(line):
                offenders.append(f"src/{name}:{lineno}: {line.strip()}")
    assert not offenders, (
        "shipped source claims MIT while the license is Apache 2.0-NC: "
        + "; ".join(offenders)
    )


def test_cargo_toml_points_at_the_repo_license():
    """gpui-memory-view must reference the repository LICENSE file."""
    cargo = _read("gpui-memory-view", "Cargo.toml")
    assert 'license-file = "../LICENSE"' in cargo