"""Tests for CLI."""

import subprocess
import sys
from pathlib import Path

import pytest

from polypolarism.cli import check_directory, check_file, format_results, main

FIXTURES_DIR = Path(__file__).parent / "fixtures"


class TestCheckFile:
    """Test file checking functionality."""

    def test_check_valid_file(self):
        """Check a valid Python file."""
        valid_file = FIXTURES_DIR / "valid" / "basic_join.py"
        results = check_file(valid_file)

        assert len(results) == 1
        assert results[0].passed is True

    def test_check_invalid_file(self):
        """Check an invalid Python file."""
        invalid_file = FIXTURES_DIR / "invalid" / "join_missing_column.py"
        results = check_file(invalid_file)

        assert len(results) == 1
        assert results[0].passed is False

    def test_check_file_not_found(self):
        """Handle non-existent file."""
        with pytest.raises(FileNotFoundError):
            check_file(Path("/nonexistent/file.py"))

    def test_check_file_with_multiple_functions(self):
        """Check file with multiple annotated functions."""
        # The chained_operations.py has one function
        file_path = FIXTURES_DIR / "valid" / "chained_operations.py"
        results = check_file(file_path)

        assert len(results) >= 1


class TestCheckDirectory:
    """Test directory checking functionality."""

    def test_check_valid_directory(self):
        """Check all files in valid directory."""
        valid_dir = FIXTURES_DIR / "valid"
        results = check_directory(valid_dir)

        # Should have results for all 5 valid test files
        assert len(results) >= 5
        # All should pass
        assert all(r.passed for r in results)

    def test_check_invalid_directory(self):
        """Check all files in invalid directory."""
        invalid_dir = FIXTURES_DIR / "invalid"
        results = check_directory(invalid_dir)

        # Should have results for invalid test files
        assert len(results) >= 5
        # At least some should fail (helper functions may pass)
        assert any(not r.passed for r in results)

    def test_check_empty_directory(self, tmp_path):
        """Check an empty directory."""
        results = check_directory(tmp_path)
        assert results == []

    def test_filter_nonbool_fixture_fails_with_non_boolean_predicate(self):
        """Issue #28 fixture: non-boolean filter predicate."""
        results = check_file(FIXTURES_DIR / "invalid" / "filter_nonbool_predicate.py")

        assert len(results) == 1
        assert results[0].passed is False
        assert any("pple-non-boolean-predicate" in str(e) for e in results[0].errors)

    def test_sort_missing_column_fixture_fails_with_column_not_found(self):
        """Issue #29 fixture: sort key column doesn't exist."""
        results = check_file(FIXTURES_DIR / "invalid" / "sort_missing_column.py")

        assert len(results) == 1
        assert results[0].passed is False
        assert any("pple-column-not-found" in str(e) for e in results[0].errors)

    def test_when_nonbool_fixture_fails_with_non_boolean_predicate(self):
        """Issue #37 fixture: non-boolean pl.when condition."""
        results = check_file(FIXTURES_DIR / "invalid" / "when_nonbool_condition.py")

        assert len(results) == 1
        assert results[0].passed is False
        assert any(
            "pple-non-boolean-predicate" in str(e) and "when" in str(e) for e in results[0].errors
        )

    def test_when_mixed_branches_fixture_fails(self):
        """Issue #40 fixture: mixed when/then/otherwise branches infer String,
        so the int declaration (coerce=False) fails."""
        results = check_file(FIXTURES_DIR / "invalid" / "when_mixed_branches_declared_int.py")

        assert len(results) == 1
        assert results[0].passed is False

    def test_namespace_wrong_dtype_fixture_fails_with_wrong_namespace_dtype(self):
        """Issue #31 fixture: namespace accessors on wrong-dtype columns."""
        results = check_file(FIXTURES_DIR / "invalid" / "namespace_wrong_dtype.py")

        assert len(results) == 3
        assert all(r.passed is False for r in results)
        assert all(any("pple-wrong-namespace-dtype" in str(e) for e in r.errors) for r in results)

    def test_over_missing_column_fixture_fails_with_column_not_found(self):
        """Issue #32 fixture: over() partition column doesn't exist."""
        results = check_file(FIXTURES_DIR / "invalid" / "over_missing_column.py")

        assert len(results) == 1
        assert results[0].passed is False
        assert any(
            "pple-undeclared-column" in str(e) and "ghost" in str(e) for e in results[0].errors
        )

    def test_compare_incompatible_fixture_fails_with_incompatible_operands(self):
        """Issue #33 fixture: String == Int64 comparison and Int64.is_in(list-of-str)."""
        results = check_file(FIXTURES_DIR / "invalid" / "compare_incompatible.py")

        assert len(results) == 2
        for result in results:
            assert result.passed is False
            assert any("pple-incompatible-operands" in str(e) for e in result.errors)

    def test_cast_impossible_fixture_fails_with_invalid_cast(self):
        """Issue #34 fixture: List(Int64) -> Int64 cast is structurally impossible."""
        results = check_file(FIXTURES_DIR / "invalid" / "cast_impossible.py")

        assert len(results) == 1
        assert results[0].passed is False
        assert any("pple-invalid-cast" in str(e) for e in results[0].errors)

    def test_duplicate_output_fixture_fails_with_duplicate_column(self):
        """Issue #36 fixture: two select outputs share the name 'a'."""
        results = check_file(FIXTURES_DIR / "invalid" / "duplicate_output.py")

        assert len(results) == 1
        assert results[0].passed is False
        assert any("pple-duplicate-column" in str(e) for e in results[0].errors)

    def test_plural_col_exprs_fixture_passes(self):
        """Issue #42 fixture: plural pl.col inside expressions expands per column."""
        results = check_file(FIXTURES_DIR / "valid" / "plural_col_exprs.py")

        assert len(results) == 2
        assert all(r.passed for r in results), [r.errors for r in results]

    def test_list_eval_bad_body_fixture_fails_with_incompatible_operands(self):
        """Issue #44 fixture: Int+String inside list.eval on a List(Int64) column."""
        results = check_file(FIXTURES_DIR / "invalid" / "list_eval_bad_body.py")

        assert len(results) == 1
        assert results[0].passed is False
        assert any("pple-incompatible-operands" in str(e) for e in results[0].errors)

    def test_list_eval_body_fixture_passes(self):
        """Issue #44 fixture: a valid eval body keeps List(Int64) (strict schema)."""
        results = check_file(FIXTURES_DIR / "valid" / "list_eval_body.py")

        assert len(results) == 1
        assert results[0].passed is True, results[0].errors

    def test_over_join_diff_fixture_passes(self):
        """Issues #45/#46 fixture: over(mapping_strategy=...) and temporal diff."""
        results = check_file(FIXTURES_DIR / "valid" / "over_join_diff.py")

        assert len(results) == 4
        assert all(r.passed for r in results), [r.errors for r in results]


class TestCheckWarningFixtures:
    """Files in fixtures/warning produce warnings but still pass type-check."""

    def test_warning_fixtures_pass_with_warnings(self):
        warning_dir = FIXTURES_DIR / "warning"
        results = check_directory(warning_dir)
        assert len(results) >= 3
        # Every function passes (warnings don't fail)
        assert all(r.passed for r in results)
        # Every function carries at least one warning
        assert all(r.warnings for r in results)
        # pplw-* codes show up
        all_warnings = [w for r in results for w in r.warnings]
        assert any("pplw-missing-return-dtype" in w for w in all_warnings)
        assert any("pplw-unknown-function" in w for w in all_warnings)
        assert any("pplw-untyped-callable" in w for w in all_warnings)

    def test_cli_exits_zero_with_only_warnings(self, tmp_path):
        warning_dir = FIXTURES_DIR / "warning"
        rc = main([str(warning_dir)])
        # passed=True for every function so the CLI returns 0.
        assert rc == 0

    def test_check_directory_not_found(self):
        """Handle non-existent directory."""
        with pytest.raises(FileNotFoundError):
            check_directory(Path("/nonexistent/directory"))


class TestFormatResults:
    """Test result formatting."""

    def test_format_passed_result(self):
        """Format a passed check result."""
        from polypolarism.checker import CheckResult

        result = CheckResult(function_name="my_func", passed=True, errors=[])
        output = format_results([result])

        assert "my_func" in output
        assert "pass" in output.lower() or "ok" in output.lower()

    def test_format_failed_result_with_errors(self):
        """Format a failed check result with errors."""
        from polypolarism.checker import CheckError, CheckResult, MissingColumn
        from polypolarism.types import Utf8

        errors: list[CheckError] = [MissingColumn("name", Utf8())]
        result = CheckResult(function_name="bad_func", passed=False, errors=errors)
        output = format_results([result])

        assert "bad_func" in output
        assert "name" in output

    def test_format_multiple_results(self):
        """Format multiple results."""
        from polypolarism.checker import CheckResult

        results = [
            CheckResult(function_name="func1", passed=True, errors=[]),
            CheckResult(function_name="func2", passed=False, errors=["error"]),
        ]
        output = format_results(results)

        assert "func1" in output
        assert "func2" in output


class TestSchemaDiffBlock:
    """When 2+ schema mismatches occur, the formatter appends a diff block."""

    def test_single_mismatch_has_no_diff_block(self):
        from polypolarism.checker import CheckError, CheckResult, TypeDifference
        from polypolarism.types import Float64, Int64

        errors: list[CheckError] = [TypeDifference("a", Int64(), Float64())]
        result = CheckResult(function_name="f", passed=False, errors=errors)
        output = format_results([result])
        # Per-line error still shown
        assert "Int64" in output and "Float64" in output
        # No diff block heading
        assert "schema diff" not in output

    def test_multiple_mismatches_render_diff_block(self):
        from polypolarism.checker import (
            CheckError,
            CheckResult,
            ExtraColumn,
            MissingColumn,
            TypeDifference,
        )
        from polypolarism.types import Float64, Int64, Utf8

        errors: list[CheckError] = [
            TypeDifference("a", Int64(), Float64()),
            TypeDifference("b", Float64(), Utf8()),
            MissingColumn("c", Int64()),
            ExtraColumn("d", Utf8()),
        ]
        result = CheckResult(function_name="f", passed=False, errors=errors)
        output = format_results([result])
        # Per-line errors still present
        assert "Column 'a'" in output or "a" in output
        # Diff block appears
        assert "schema diff" in output
        # Each affected column shows up in the block
        for col in ("a", "b", "c", "d"):
            assert col in output
        # Status keywords are present
        assert "mismatch" in output
        assert "missing" in output
        assert "extra" in output


_ANNOTATED_TEMPLATE = """
import pandera.polars as pa
from pandera.typing.polars import DataFrame

class IdSchema(pa.DataFrameModel):
    id: int

def {name}(data: DataFrame[IdSchema]) -> DataFrame[IdSchema]:
    return data
"""


class TestFileAttribution:
    """Text output names the file each result group came from, so
    multi-file runs are attributable (user report 2026-06-12)."""

    def _run_main(self, monkeypatch, capsys, *argv: str) -> str:
        monkeypatch.setattr(sys, "argv", ["polypolarism", "--no-color", *argv])
        main()
        return capsys.readouterr().out

    def test_multi_file_run_groups_under_file_headers(self, tmp_path, monkeypatch, capsys):
        (tmp_path / "alpha.py").write_text(_ANNOTATED_TEMPLATE.format(name="f_alpha"))
        (tmp_path / "beta.py").write_text(_ANNOTATED_TEMPLATE.format(name="f_beta"))

        output = self._run_main(monkeypatch, capsys, str(tmp_path))

        alpha_header = output.index(str(tmp_path / "alpha.py"))
        beta_header = output.index(str(tmp_path / "beta.py"))
        # Each function is listed after its own file's header and before
        # the next file's header.
        assert alpha_header < output.index("f_alpha") < beta_header
        assert beta_header < output.index("f_beta")

    def test_same_function_name_keeps_per_file_line_numbers(self, tmp_path, monkeypatch, capsys):
        """Two files defining the same function name must each report
        their own line number (the flat dict merge used to let the last
        file win for both)."""
        (tmp_path / "one.py").write_text(_ANNOTATED_TEMPLATE.format(name="process"))
        # Same function name, shifted down by extra leading lines.
        (tmp_path / "two.py").write_text("\n\n\n\n" + _ANNOTATED_TEMPLATE.format(name="process"))

        output = self._run_main(monkeypatch, capsys, str(tmp_path))

        one_part = output[output.index(str(tmp_path / "one.py")) :]
        two_part = output[output.index(str(tmp_path / "two.py")) :]
        assert "process (line 8):" in one_part
        assert "process (line 12):" in two_part

    def test_single_file_run_shows_file_header(self, tmp_path, monkeypatch, capsys):
        target = tmp_path / "solo.py"
        target.write_text(_ANNOTATED_TEMPLATE.format(name="f_solo"))

        output = self._run_main(monkeypatch, capsys, str(target))

        assert str(target) in output
        assert "f_solo (line 8): OK" in output

    def test_unannotated_file_is_still_listed(self, tmp_path, monkeypatch, capsys):
        """A checked file with no annotated functions appears with a note,
        so the user can tell it was targeted."""
        (tmp_path / "annotated.py").write_text(_ANNOTATED_TEMPLATE.format(name="f_ann"))
        (tmp_path / "plain.py").write_text("x = 1\n")

        output = self._run_main(monkeypatch, capsys, str(tmp_path))

        assert str(tmp_path / "plain.py") in output
        plain_part = output[output.index(str(tmp_path / "plain.py")) :]
        assert "no functions with DataFrame[Schema] annotations" in plain_part

    def test_summary_stays_aggregated_across_files(self, tmp_path, monkeypatch, capsys):
        (tmp_path / "alpha.py").write_text(_ANNOTATED_TEMPLATE.format(name="f_alpha"))
        (tmp_path / "beta.py").write_text(_ANNOTATED_TEMPLATE.format(name="f_beta"))

        output = self._run_main(monkeypatch, capsys, str(tmp_path))

        assert "All 2 function(s) passed." in output


class TestMainExitCode:
    """Test CLI exit codes."""

    def test_main_with_valid_file_exits_zero(self, tmp_path, monkeypatch):
        """CLI exits with 0 when all checks pass."""
        # Create a valid test file
        test_file = tmp_path / "valid.py"
        test_file.write_text("""
import pandera.polars as pa
from pandera.typing.polars import DataFrame

class IdSchema(pa.DataFrameModel):
    id: int

def identity(data: DataFrame[IdSchema]) -> DataFrame[IdSchema]:
    return data
""")
        monkeypatch.setattr(sys, "argv", ["polypolarism", str(test_file)])

        exit_code = main()
        assert exit_code == 0

    def test_main_with_invalid_file_exits_nonzero(self, tmp_path, monkeypatch):
        """CLI exits with non-zero when checks fail."""
        # Create an invalid test file
        test_file = tmp_path / "invalid.py"
        test_file.write_text("""
import pandera.polars as pa
from pandera.typing.polars import DataFrame

class InSchema(pa.DataFrameModel):
    id: int

class OutSchema(pa.DataFrameModel):
    id: int
    extra: str

def bad(data: DataFrame[InSchema]) -> DataFrame[OutSchema]:
    return data
""")
        monkeypatch.setattr(sys, "argv", ["polypolarism", str(test_file)])

        exit_code = main()
        assert exit_code != 0


class TestCLIIntegration:
    """Integration tests for CLI using subprocess."""

    def test_cli_help(self):
        """CLI shows help message."""
        result = subprocess.run(
            [sys.executable, "-m", "polypolarism", "--help"],
            capture_output=True,
            text=True,
        )
        # argparse returns 0 for --help
        assert result.returncode == 0
        assert "polypolarism" in result.stdout.lower() or "usage" in result.stdout.lower()

    def test_cli_version(self):
        """CLI shows version."""
        result = subprocess.run(
            [sys.executable, "-m", "polypolarism", "--version"],
            capture_output=True,
            text=True,
        )
        assert result.returncode == 0

    def test_cli_check_valid_file(self):
        """CLI checks a valid file successfully."""
        valid_file = FIXTURES_DIR / "valid" / "basic_join.py"
        result = subprocess.run(
            [sys.executable, "-m", "polypolarism", str(valid_file)],
            capture_output=True,
            text=True,
        )
        assert result.returncode == 0

    def test_cli_check_invalid_file(self):
        """CLI fails for invalid file."""
        invalid_file = FIXTURES_DIR / "invalid" / "join_missing_column.py"
        result = subprocess.run(
            [sys.executable, "-m", "polypolarism", str(invalid_file)],
            capture_output=True,
            text=True,
        )
        assert result.returncode != 0

    def test_cli_check_directory(self):
        """CLI checks all files in a directory."""
        valid_dir = FIXTURES_DIR / "valid"
        # Default-profile fixtures; don't let the repo's own lockfile pick
        # the polars profile.
        result = subprocess.run(
            [sys.executable, "-m", "polypolarism", "--no-version-check", str(valid_dir)],
            capture_output=True,
            text=True,
        )
        assert result.returncode == 0


class TestFormatOption:
    """Test --format option for different output formats."""

    def test_format_json_outputs_valid_json(self, tmp_path):
        """--format json outputs valid JSON."""
        import json

        test_file = tmp_path / "test.py"
        test_file.write_text("""
import pandera.polars as pa
from pandera.typing.polars import DataFrame

class IdSchema(pa.DataFrameModel):
    id: int

def identity(data: DataFrame[IdSchema]) -> DataFrame[IdSchema]:
    return data
""")

        result = subprocess.run(
            [sys.executable, "-m", "polypolarism", "--format", "json", str(test_file)],
            capture_output=True,
            text=True,
        )

        assert result.returncode == 0
        # Output should be valid JSON
        data = json.loads(result.stdout)
        assert "diagnostics" in data

    def test_format_json_with_errors(self, tmp_path):
        """--format json includes errors in output."""
        import json

        test_file = tmp_path / "test.py"
        test_file.write_text("""
import pandera.polars as pa
from pandera.typing.polars import DataFrame

class InSchema(pa.DataFrameModel):
    id: int

class OutSchema(pa.DataFrameModel):
    id: int
    missing: str

def bad(data: DataFrame[InSchema]) -> DataFrame[OutSchema]:
    return data
""")

        result = subprocess.run(
            [sys.executable, "-m", "polypolarism", "--format", "json", str(test_file)],
            capture_output=True,
            text=True,
        )

        assert result.returncode != 0  # Errors should cause non-zero exit
        data = json.loads(result.stdout)
        assert len(data["diagnostics"]) >= 1
        assert any("missing" in d["message"].lower() for d in data["diagnostics"])
        # Return-type mismatches carry the structured family code (issue #70).
        assert any(d.get("code") == "pple-return-type" for d in data["diagnostics"])

    def test_format_text_is_default(self, tmp_path):
        """--format text is the default format."""
        test_file = tmp_path / "test.py"
        test_file.write_text("""
import pandera.polars as pa
from pandera.typing.polars import DataFrame

class IdSchema(pa.DataFrameModel):
    id: int

def identity(data: DataFrame[IdSchema]) -> DataFrame[IdSchema]:
    return data
""")

        result_default = subprocess.run(
            [sys.executable, "-m", "polypolarism", str(test_file)],
            capture_output=True,
            text=True,
        )

        result_text = subprocess.run(
            [sys.executable, "-m", "polypolarism", "--format", "text", str(test_file)],
            capture_output=True,
            text=True,
        )

        # Both should exit with 0
        assert result_default.returncode == 0
        assert result_text.returncode == 0
        # Both should produce similar output (not JSON)
        assert "identity" in result_default.stdout
        assert "identity" in result_text.stdout


# ---------------------------------------------------------------------------
# Pre-commit-style invocation: callers pass an explicit list of file paths.
# These tests lock the CLI's behaviour for that shape.
# ---------------------------------------------------------------------------

VALID_SOURCE = """
import pandera.polars as pa
from pandera.typing.polars import DataFrame

class IdSchema(pa.DataFrameModel):
    id: int

def identity(data: DataFrame[IdSchema]) -> DataFrame[IdSchema]:
    return data
"""


INVALID_SOURCE = """
import pandera.polars as pa
from pandera.typing.polars import DataFrame

class InSchema(pa.DataFrameModel):
    id: int

class OutSchema(pa.DataFrameModel):
    id: int
    missing: str

def bad(data: DataFrame[InSchema]) -> DataFrame[OutSchema]:
    return data
"""


SYNTAX_ERROR_SOURCE = "def broken(:\n"


class TestSyntaxErrorHandling:
    """Files that fail to parse must be reported as failures, not silently skipped."""

    def test_check_file_returns_failure_for_syntax_error(self, tmp_path):
        broken = tmp_path / "broken.py"
        broken.write_text(SYNTAX_ERROR_SOURCE)

        results = check_file(broken)

        assert len(results) == 1
        assert results[0].passed is False
        assert any("SyntaxError" in str(e) for e in results[0].errors)

    def test_check_directory_includes_syntax_error_failures(self, tmp_path):
        (tmp_path / "good.py").write_text(VALID_SOURCE)
        (tmp_path / "broken.py").write_text(SYNTAX_ERROR_SOURCE)

        results = check_directory(tmp_path)

        assert any(not r.passed and "SyntaxError" in str(r.errors) for r in results), (
            "directory scan must surface parse failures, not silently swallow them"
        )

    def test_main_exit_code_nonzero_when_syntax_error_in_directory(self, tmp_path, monkeypatch):
        (tmp_path / "good.py").write_text(VALID_SOURCE)
        (tmp_path / "broken.py").write_text(SYNTAX_ERROR_SOURCE)
        monkeypatch.setattr(sys, "argv", ["polypolarism", str(tmp_path)])

        assert main() != 0


class TestMultiFileInvocation:
    """pre-commit invokes the CLI as `polypolarism a.py b.py c.py ...`."""

    def test_main_accepts_multiple_files(self, tmp_path, monkeypatch):
        valid = tmp_path / "valid.py"
        valid.write_text(VALID_SOURCE)
        invalid = tmp_path / "invalid.py"
        invalid.write_text(INVALID_SOURCE)

        monkeypatch.setattr(sys, "argv", ["polypolarism", str(valid), str(invalid)])

        assert main() != 0

    def test_main_all_valid_multi_file_exits_zero(self, tmp_path, monkeypatch):
        a = tmp_path / "a.py"
        b = tmp_path / "b.py"
        a.write_text(VALID_SOURCE)
        b.write_text(VALID_SOURCE)

        monkeypatch.setattr(sys, "argv", ["polypolarism", str(a), str(b)])

        assert main() == 0

    def test_cli_multi_file_text_output_lists_each_function(self, tmp_path):
        valid = tmp_path / "valid.py"
        valid.write_text(VALID_SOURCE)
        invalid = tmp_path / "invalid.py"
        invalid.write_text(INVALID_SOURCE)

        result = subprocess.run(
            [sys.executable, "-m", "polypolarism", str(valid), str(invalid)],
            capture_output=True,
            text=True,
        )

        assert result.returncode != 0
        assert "identity" in result.stdout
        assert "bad" in result.stdout

    def test_cli_multi_file_json_attributes_diagnostics_per_file(self, tmp_path):
        import json

        good = tmp_path / "good.py"
        good.write_text(VALID_SOURCE)
        bad_a = tmp_path / "bad_a.py"
        bad_a.write_text(INVALID_SOURCE)
        bad_b = tmp_path / "bad_b.py"
        bad_b.write_text(INVALID_SOURCE)

        result = subprocess.run(
            [
                sys.executable,
                "-m",
                "polypolarism",
                "--format",
                "json",
                str(good),
                str(bad_a),
                str(bad_b),
            ],
            capture_output=True,
            text=True,
        )

        assert result.returncode != 0
        data = json.loads(result.stdout)
        assert "diagnostics" in data

        files_in_output = {d["file"] for d in data["diagnostics"]}
        # Every diagnostic should know which file produced it. The bad files
        # should both appear; the good file should not generate diagnostics.
        assert str(bad_a) in files_in_output
        assert str(bad_b) in files_in_output
        assert str(good) not in files_in_output

    def test_cli_multi_file_json_includes_syntax_errors(self, tmp_path):
        import json

        valid = tmp_path / "valid.py"
        valid.write_text(VALID_SOURCE)
        broken = tmp_path / "broken.py"
        broken.write_text(SYNTAX_ERROR_SOURCE)

        result = subprocess.run(
            [
                sys.executable,
                "-m",
                "polypolarism",
                "--format",
                "json",
                str(valid),
                str(broken),
            ],
            capture_output=True,
            text=True,
        )

        assert result.returncode != 0
        data = json.loads(result.stdout)
        assert any(
            d.get("file") == str(broken) and "SyntaxError" in d["message"]
            for d in data["diagnostics"]
        )


class TestVerboseTrace:
    """-v / --verbose renders the inference trace under each function."""

    SOURCE = """
import pandera.polars as pa
import polars as pl
from pandera.typing.polars import DataFrame

class Sales(pa.DataFrameModel):
    sku: str
    qty: int

    class Config:
        strict = True

def f(df: DataFrame[Sales]) -> DataFrame[Sales]:
    return df.filter(pl.col("qty") > 0)
"""

    def test_verbose_shows_trace(self, tmp_path, monkeypatch, capsys):
        target = tmp_path / "t.py"
        target.write_text(self.SOURCE)
        monkeypatch.setattr(sys, "argv", ["polypolarism", "--no-color", "-v", str(target)])
        main()
        out = capsys.readouterr().out
        assert "trace:" in out
        assert "param df" in out
        assert "DataFrame{sku: Utf8, qty: Int64} (strict, schema=Sales)" in out
        assert "return" in out

    def test_default_output_has_no_trace(self, tmp_path, monkeypatch, capsys):
        target = tmp_path / "t.py"
        target.write_text(self.SOURCE)
        monkeypatch.setattr(sys, "argv", ["polypolarism", "--no-color", str(target)])
        main()
        out = capsys.readouterr().out
        assert "trace:" not in out


_UINT64_SOURCE = """
import pandera.polars as pa
import polars as pl
from pandera.typing.polars import DataFrame

class In(pa.DataFrameModel):
    a: pl.Int64
    b: pl.UInt64

class Out(pa.DataFrameModel):
    x: pl.Float64

def f(df: DataFrame[In]) -> DataFrame[Out]:
    return df.select(x=pl.col("a") + pl.col("b"))
"""


class TestVersionProfileSelection:
    """The CLI analyzes under the profile of the detected polars version (ADR-0011).

    ``Int64 + UInt64`` is Float64 on polars 1.x and Int128 on 2.x, so a
    ``Float64`` declaration passes only under the 1.x profile.
    """

    def _project(self, tmp_path: Path, lock_polars: str | None) -> Path:
        tmp_path.mkdir(parents=True, exist_ok=True)
        (tmp_path / "pyproject.toml").write_text('[project]\nname = "p"\nversion = "0"\n')
        if lock_polars is not None:
            (tmp_path / "uv.lock").write_text(
                f'version = 1\n\n[[package]]\nname = "polars"\nversion = "{lock_polars}"\n'
            )
        target = tmp_path / "m.py"
        target.write_text(_UINT64_SOURCE)
        return target

    def test_cli_override_selects_profile(self, tmp_path: Path) -> None:
        target = self._project(tmp_path, None)
        assert main(["--no-color", "--polars-version", "1.44", str(target)]) == 0
        assert main(["--no-color", "--polars-version", "2.1", str(target)]) == 1

    def test_lockfile_selects_profile(self, tmp_path: Path) -> None:
        assert main(["--no-color", str(self._project(tmp_path / "a", "1.44.2"))]) == 0

    def test_lockfile_2x(self, tmp_path: Path) -> None:
        assert main(["--no-color", str(self._project(tmp_path / "b", "2.1.0"))]) == 1

    def test_no_version_check_uses_default_unless_overridden(self, tmp_path: Path) -> None:
        target = self._project(tmp_path, "1.44.2")
        # Detection skipped -> newest profile, despite the 1.x lockfile.
        assert main(["--no-color", "--no-version-check", str(target)]) == 1
        assert (
            main(["--no-color", "--no-version-check", "--polars-version", "1.44", str(target)])
            == 0
        )
