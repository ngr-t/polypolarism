"""Golden-file fixture harness — compiler-style "UI tests".

Modeled on rustc's UI test suite and LLVM lit/FileCheck: every fixture under
``tests/fixtures/{valid,invalid,warning}/`` is discovered automatically, run
through the real ``check_file()`` entry point, and its full diagnostic output
(status, errors, warnings per function) is compared against the ``.expected``
golden file sitting next to the fixture.

Category invariants, enforced independently of the golden contents so a
stale golden can never bless a category violation:

* ``valid/``   — every function passes
* ``invalid/`` — at least one function fails
* ``warning/`` — every function passes and at least one emits a warning

Fixtures directly under ``tests/fixtures/`` are checked under the default
(newest) polars / pandera profiles. Version-specific fixtures live in a
profile directory — ``tests/fixtures/<profile>/{valid,invalid,warning}/`` —
and are checked under that profile (ADR-0011); see ``PROFILE_DIRS``.

When diagnostics change intentionally, regenerate the goldens and review the
diff in git like any other code change:

    POLYPOLARISM_UPDATE_EXPECTED=1 uv run pytest tests/test_fixtures.py
"""

from __future__ import annotations

import os
import re
from pathlib import Path

import pytest

import polypolarism.diagnostics as diagnostics
from polypolarism.checker import CheckResult
from polypolarism.cli import check_file
from polypolarism.compat.profile import (
    PANDERA_PRE_0_36,
    POLARS_1_X,
    PanderaProfile,
    PolarsProfile,
    use_profiles,
)

FIXTURES_DIR = Path(__file__).parent / "fixtures"
CATEGORIES = ("valid", "invalid", "warning")

# Profile directory (relative to FIXTURES_DIR; "" = the default profiles)
# -> the (polars, pandera) profiles its fixtures are checked under. ``None``
# keeps the default for that library.
PROFILE_DIRS: dict[str, tuple[PolarsProfile | None, PanderaProfile | None]] = {
    "": (None, None),
    "polars1": (POLARS_1_X, None),
    "pandera_pre036": (None, PANDERA_PRE_0_36),
    "polars1_pandera_pre036": (POLARS_1_X, PANDERA_PRE_0_36),
}


def category_dirs() -> list[tuple[str, str, Path]]:
    """Every ``(profile_dir, category, directory)`` holding fixtures."""
    return [
        (profile_dir, category, FIXTURES_DIR / profile_dir / category)
        for profile_dir in PROFILE_DIRS
        for category in CATEGORIES
    ]


UPDATE = os.environ.get("POLYPOLARISM_UPDATE_EXPECTED") == "1"

DIAGNOSTIC_CODE = re.compile(r"ppl[ew]-[a-z-]+")

# Diagnostic codes that cannot be triggered from a self-contained fixture
# file. Each entry must name the unit test that covers it instead.
FIXTURE_EXEMPT_CODES = {
    "pplw-unsupported-version",  # environment version floor — covered by test_version_check.py
    # imported @rowpoly helper that doesn't provably preserve its row variable
    # (#112): can only fire from a CROSS-MODULE import resolved on disk, not a
    # self-contained single-file fixture. Covered by
    # tests/test_cross_module_helpers.py::TestImportedRowpolyHelperPreservation.
    "pplw-rowpoly-not-threaded",
}


def render_report(results: list[CheckResult]) -> str:
    """Render check results as a stable, human-reviewable diagnostic report."""
    lines: list[str] = []
    for result in results:
        if not result.passed:
            status = "FAIL"
        elif result.warnings:
            status = "WARN"
        else:
            status = "OK"
        lines.append(f"{result.function_name}: {status}")
        lines.extend(f"  error: {error}" for error in result.errors)
        lines.extend(f"  warning: {warning}" for warning in result.warnings)
        # Leniency notes make leniency-mediated passes reviewable: a fixture
        # that passes only via Unknown / open-frame / coerce shows it here,
        # so new dependence on leniency appears as a golden diff (ADR-0003).
        lines.extend(f"  via: {note}" for note in result.leniency)
    return "\n".join(lines) + "\n"


def test_render_report_includes_leniency_notes() -> None:
    """Leniency-mediated passes must be visible in the golden text, so any
    new dependence on leniency shows up as a reviewable golden diff."""
    results = [
        CheckResult(
            function_name="lenient_fn",
            passed=True,
            leniency=["column 'a': passed via Unknown"],
        ),
        CheckResult(function_name="precise_fn", passed=True),
    ]
    report = render_report(results)
    assert report == ("lenient_fn: OK\n  via: column 'a': passed via Unknown\nprecise_fn: OK\n")


def _discover() -> list:
    params = []
    for profile_dir, category, directory in category_dirs():
        for path in sorted(directory.glob("*.py")):
            fixture_id = str(path.relative_to(FIXTURES_DIR))
            params.append(pytest.param(profile_dir, category, path, id=fixture_id))
    return params


def test_profile_dirs_are_known() -> None:
    """A stray directory under fixtures/ would silently go unchecked."""
    known = set(PROFILE_DIRS) | set(CATEGORIES)
    stray = [
        p.name
        for p in FIXTURES_DIR.iterdir()
        if p.is_dir() and p.name not in known and not p.name.startswith((".", "_"))
    ]
    assert not stray, f"unknown fixture directories (add to PROFILE_DIRS?): {stray}"


def _assert_category_invariant(category: str, results: list[CheckResult], fixture: Path) -> None:
    if category == "valid":
        failed = [r.function_name for r in results if not r.passed]
        assert not failed, f"valid fixture {fixture.name} has failing functions: {failed}"
    elif category == "invalid":
        assert any(not r.passed for r in results), (
            f"invalid fixture {fixture.name} produced no errors — "
            "move it to valid/ or fix the checker"
        )
    elif category == "warning":
        failed = [r.function_name for r in results if not r.passed]
        assert not failed, f"warning fixture {fixture.name} has failing functions: {failed}"
        assert any(r.warnings for r in results), (
            f"warning fixture {fixture.name} produced no warnings — "
            "move it to valid/ or fix the analyzer"
        )


@pytest.mark.parametrize(("profile_dir", "category", "fixture"), _discover())
def test_fixture_against_golden(profile_dir: str, category: str, fixture: Path) -> None:
    polars, pandera = PROFILE_DIRS[profile_dir]
    with use_profiles(polars=polars, pandera=pandera):
        results = check_file(fixture)
    assert results, f"fixture {fixture.name} contains no checkable functions"
    _assert_category_invariant(category, results, fixture)

    report = render_report(results)
    expected_path = fixture.with_suffix(".expected")

    if UPDATE:
        expected_path.write_text(report)

    assert expected_path.exists(), (
        f"missing golden file {expected_path.name} — generate it with "
        "POLYPOLARISM_UPDATE_EXPECTED=1 uv run pytest tests/test_fixtures.py "
        "and review the result before committing"
    )
    assert report == expected_path.read_text(), (
        f"diagnostics for {fixture.name} diverge from {expected_path.name}. "
        "If the change is intentional, regenerate with "
        "POLYPOLARISM_UPDATE_EXPECTED=1 and review the golden diff."
    )


def test_no_orphaned_golden_files() -> None:
    """Every .expected file must belong to a still-existing fixture."""
    orphans = [
        expected
        for _, _, directory in category_dirs()
        for expected in directory.glob("*.expected")
        if not expected.with_suffix(".py").exists()
    ]
    assert not orphans, f"golden files without fixtures: {[o.name for o in orphans]}"


def test_every_diagnostic_code_is_exercised_by_a_fixture() -> None:
    """Each diagnostic code in ``diagnostics.ALL_CODES`` must appear in at
    least one golden file, so no diagnostic can silently lose its end-to-end
    test.
    """
    defined = set(diagnostics.ALL_CODES)
    covered: set[str] = set()
    for _, _, directory in category_dirs():
        for expected in directory.glob("*.expected"):
            covered.update(DIAGNOSTIC_CODE.findall(expected.read_text()))

    missing = defined - covered - FIXTURE_EXEMPT_CODES
    assert not missing, (
        f"diagnostic codes without a covering fixture: {sorted(missing)} — "
        "add a fixture under tests/fixtures/ or add the code to "
        "FIXTURE_EXEMPT_CODES with a pointer to its unit test"
    )

    stale_exemptions = FIXTURE_EXEMPT_CODES & covered
    assert not stale_exemptions, (
        f"codes in FIXTURE_EXEMPT_CODES are now fixture-covered: {sorted(stale_exemptions)}"
    )
