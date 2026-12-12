"""Version-split behavior: polars 1.x vs 2.x, pandera < 0.36 vs >= 0.36 (ADR-0011).

Every test pins the cell under BOTH profiles so a regression on either side
is caught. Ground truth: polars 1.44.2 vs 2.1.0, pandera 0.33.1 vs 0.36.0.
"""

from __future__ import annotations

import textwrap

import pytest

from polypolarism.analyzer import analyze_source
from polypolarism.compat.profile import (
    DEFAULT_PANDERA_PROFILE,
    DEFAULT_POLARS_PROFILE,
    PANDERA_0_36,
    PANDERA_PRE_0_36,
    POLARS_1_X,
    POLARS_2_X,
    PanderaProfile,
    PolarsProfile,
    pandera_profile,
    pandera_profile_for,
    polars_profile,
    polars_profile_for,
    profiles_for,
    use_profiles,
)
from polypolarism.expr_infer import supertype
from polypolarism.types import Float64, Int8, Int64, Int128, UInt32, UInt64
from polypolarism.version_check import DetectedVersion, Version, VersionInfo


def _analyze(
    fields: str,
    body: str,
    *,
    polars: PolarsProfile = POLARS_2_X,
    pandera: PanderaProfile | None = None,
    prelude: str = "",
):
    src = textwrap.dedent(
        f"""
        import polars as pl
        import pandera.polars as pa
        from pandera.typing.polars import DataFrame
        {prelude}
        class In(pa.DataFrameModel):
        """
    )
    src += textwrap.indent(textwrap.dedent(fields).strip(), "    ") + "\n"
    src += "def f(df: DataFrame[In]):\n"
    src += textwrap.indent(textwrap.dedent(body).strip(), "    ") + "\n"
    with use_profiles(polars=polars, pandera=pandera):
        (analysis,) = analyze_source(src)
    return analysis


def _dtypes(analysis) -> dict[str, str]:
    assert analysis.inferred_return_type is not None, analysis.errors
    return {k: str(c.dtype) for k, c in analysis.inferred_return_type.columns.items()}


# ---------------------------------------------------------------------------
# Profile selection
# ---------------------------------------------------------------------------
class TestProfileSelection:
    def test_default_is_newest(self) -> None:
        assert polars_profile() is DEFAULT_POLARS_PROFILE is POLARS_2_X
        assert pandera_profile() is DEFAULT_PANDERA_PROFILE is PANDERA_0_36

    @pytest.mark.parametrize(
        ("version", "expected"),
        [
            (Version(1, 37), POLARS_1_X),
            (Version(1, 44, 2), POLARS_1_X),
            (Version(2, 0), POLARS_2_X),
            (Version(2, 1), POLARS_2_X),
            (None, POLARS_2_X),
        ],
    )
    def test_polars_profile_for(self, version, expected) -> None:
        assert polars_profile_for(version) is expected

    @pytest.mark.parametrize(
        ("version", "expected"),
        [
            (Version(0, 33, 1), PANDERA_PRE_0_36),
            (Version(0, 35, 9), PANDERA_PRE_0_36),
            (Version(0, 36, 0), PANDERA_0_36),
            (None, PANDERA_0_36),
        ],
    )
    def test_pandera_profile_for(self, version, expected) -> None:
        assert pandera_profile_for(version) is expected

    def test_profiles_for_version_info(self) -> None:
        info = VersionInfo(
            polars=DetectedVersion("polars", Version(1, 44, 2), "uv.lock", exact=True),
            pandera=None,
        )
        assert profiles_for(info) == (POLARS_1_X, PANDERA_0_36)

    def test_use_profiles_is_scoped(self) -> None:
        with use_profiles(polars=POLARS_1_X, pandera=PANDERA_PRE_0_36):
            assert polars_profile() is POLARS_1_X
            assert pandera_profile() is PANDERA_PRE_0_36
            with use_profiles(polars=POLARS_2_X):
                assert polars_profile() is POLARS_2_X
                assert pandera_profile() is PANDERA_PRE_0_36
        assert polars_profile() is POLARS_2_X
        assert pandera_profile() is PANDERA_0_36


# ---------------------------------------------------------------------------
# Signed x UInt64 supertype: Float64 (1.x) -> Int128 (2.x)
# ---------------------------------------------------------------------------
class TestSignedUInt64Supertype:
    @pytest.mark.parametrize(
        ("profile", "expected"), [(POLARS_1_X, Float64()), (POLARS_2_X, Int128())]
    )
    @pytest.mark.parametrize("signed", [Int8(), Int64()])
    def test_supertype(self, profile, expected, signed) -> None:
        with use_profiles(polars=profile):
            assert supertype(signed, UInt64()) == expected
            assert supertype(UInt64(), signed) == expected

    def test_narrower_unsigned_unaffected(self) -> None:
        with use_profiles(polars=POLARS_2_X):
            assert supertype(Int64(), UInt32()) == Int64()

    @pytest.mark.parametrize(
        ("profile", "expected"), [(POLARS_1_X, "Float64"), (POLARS_2_X, "Int128")]
    )
    def test_arithmetic(self, profile, expected) -> None:
        a = _analyze(
            "a: pl.Int64\nb: pl.UInt64",
            'return df.select(x=pl.col("a") + pl.col("b"))',
            polars=profile,
        )
        assert _dtypes(a) == {"x": expected}


# ---------------------------------------------------------------------------
# API removed in polars 2.0 -> pple-removed-api (2.x only)
# ---------------------------------------------------------------------------
_REMOVED_FIELDS = """
a: pl.Int64
t: pl.String
s: pl.Categorical
d: pl.Datetime
l: pl.List(pl.Int64)
"""


class TestRemovedApi:
    @pytest.mark.parametrize(
        "body",
        [
            'return df.melt(id_vars="a", value_vars="t")',
            "return df.with_row_count()",
            "return df.lazy().fetch(1)",
            'return df.group_by("a").count()',
            'return df.select(pl.col("l").flatten())',
            'return df.select(pl.col("a").where(pl.col("a") > 1))',
            'return df.select(pl.col("s").cat.get_categories())',
            'return df.select(pl.col("d").dt.with_time_unit("ms"))',
            'return df.select(pl.col("t").str.concat())',
            'return df.join(df, on="a", join_nulls=True)',
            'return df.join(df, on="a", how="outer")',
            'return df.top_k(1, by="a", descending=True)',
            'return df.select(pl.col("a").rolling_mean(2, min_periods=1))',
            'return df.select(pl.col("a").replace({1: 2}, default=0))',
            "return df.lazy().collect(streaming=True)",
        ],
    )
    def test_removed_on_2x_only(self, body: str) -> None:
        on_2x = _analyze(_REMOVED_FIELDS, body, polars=POLARS_2_X)
        assert any(e.startswith("[pple-removed-api]") for e in on_2x.errors), on_2x.errors
        assert "polars 2.0" in " ".join(on_2x.errors)
        on_1x = _analyze(_REMOVED_FIELDS, body, polars=POLARS_1_X)
        assert not any("pple-removed-api" in e for e in on_1x.errors), on_1x.errors

    @pytest.mark.parametrize(
        "body",
        [
            'return df.unpivot(index="a", on="t")',
            "return df.with_row_index()",
            'return df.group_by("a").len()',
            'return df.select(pl.col("a").filter(pl.col("a") > 1))',
            'return df.select(pl.col("t").str.join())',
            'return df.join(df, on="a", nulls_equal=True, how="full")',
            'return df.select(pl.col("a").rolling_mean(2, min_samples=1))',
            "return df.rechunk()",
        ],
    )
    def test_replacements_are_clean(self, body: str) -> None:
        a = _analyze(_REMOVED_FIELDS, body, polars=POLARS_2_X)
        assert not any("pple-removed-api" in e for e in a.errors), a.errors

    def test_removed_frame_method_reports_once(self) -> None:
        a = _analyze(_REMOVED_FIELDS, "return df.with_row_count()", polars=POLARS_2_X)
        assert len(a.errors) == 1, a.errors
        assert not a.warnings, a.warnings


# ---------------------------------------------------------------------------
# struct.rename_fields: zip-truncation (1.x) vs exact field count (2.x)
# ---------------------------------------------------------------------------
class TestRenameFieldsCount:
    FIELDS = 's: pl.Struct({"a": pl.Int64, "b": pl.Utf8})'

    @pytest.mark.parametrize("names", ['["x"]', '["x", "y", "z"]'])
    def test_count_mismatch_raises_on_2x(self, names: str) -> None:
        body = f'return df.select(pl.col("s").struct.rename_fields({names}))'
        on_2x = _analyze(self.FIELDS, body, polars=POLARS_2_X)
        assert any(
            e.startswith("[pple-wrong-namespace-dtype]") and "rename_fields" in e
            for e in on_2x.errors
        ), on_2x.errors
        on_1x = _analyze(self.FIELDS, body, polars=POLARS_1_X)
        assert on_1x.errors == []

    def test_truncation_on_1x(self) -> None:
        body = 'return df.select(pl.col("s").struct.rename_fields(["x"]))'
        a = _analyze(self.FIELDS, body, polars=POLARS_1_X)
        assert _dtypes(a) == {"s": "Struct{x: Int64}"}

    def test_exact_count_ok_on_2x(self) -> None:
        body = 'return df.select(pl.col("s").struct.rename_fields(["x", "y"]))'
        a = _analyze(self.FIELDS, body, polars=POLARS_2_X)
        assert a.errors == []
        assert _dtypes(a) == {"s": "Struct{x: Int64, y: Utf8}"}


# ---------------------------------------------------------------------------
# log / log10 / log1p / exp on non-numeric receivers: Float64 (1.x) vs error (2.x)
# ---------------------------------------------------------------------------
class TestStrictLogExp:
    @pytest.mark.parametrize("method", ["log", "log10", "log1p", "exp"])
    @pytest.mark.parametrize("dtype", ["pl.Utf8", "pl.Date", "pl.Duration", "pl.Categorical"])
    def test_non_numeric_rejected_on_2x(self, method: str, dtype: str) -> None:
        body = f'return df.select(pl.col("c").{method}())'
        on_2x = _analyze(f"c: {dtype}", body, polars=POLARS_2_X)
        assert any(e.startswith("[pple-non-numeric-operand]") for e in on_2x.errors), on_2x.errors

    @pytest.mark.parametrize("method", ["log1p", "exp"])
    @pytest.mark.parametrize("dtype", ["pl.Utf8", "pl.Date", "pl.Categorical"])
    def test_non_numeric_accepted_on_1x(self, method: str, dtype: str) -> None:
        a = _analyze(f"c: {dtype}", f'return df.select(pl.col("c").{method}())', polars=POLARS_1_X)
        assert a.errors == []
        assert _dtypes(a) == {"c": "Float64"}

    @pytest.mark.parametrize("dtype", ["pl.Int64", "pl.Boolean", "pl.Decimal(10, 2)"])
    def test_numeric_like_accepted_on_2x(self, dtype: str) -> None:
        a = _analyze(f"c: {dtype}", 'return df.select(pl.col("c").log())', polars=POLARS_2_X)
        assert a.errors == []

    def test_sqrt_unchanged(self) -> None:
        a = _analyze("c: pl.Utf8", 'return df.select(pl.col("c").sqrt())', polars=POLARS_2_X)
        assert a.errors == []


# ---------------------------------------------------------------------------
# std / rolling_std on Duration: supported (1.x) vs error (2.x)
# ---------------------------------------------------------------------------
class TestDurationStd:
    @pytest.mark.parametrize(
        "body",
        [
            'return df.select(pl.col("d").std())',
            'return df.group_by("g").agg(pl.col("d").std())',
            'return df.group_by("g").agg(pl.std("d"))',
            'return df.select(pl.col("d").rolling_std(2))',
        ],
    )
    def test_rejected_on_2x_only(self, body: str) -> None:
        fields = "g: pl.Int64\nd: pl.Duration"
        on_2x = _analyze(fields, body, polars=POLARS_2_X)
        assert on_2x.errors, body
        on_1x = _analyze(fields, body, polars=POLARS_1_X)
        assert on_1x.errors == [], on_1x.errors

    def test_duration_sum_still_ok(self) -> None:
        a = _analyze("d: pl.Duration", 'return df.select(pl.col("d").sum())', polars=POLARS_2_X)
        assert a.errors == []


class TestEntropyReceivers:
    @pytest.mark.parametrize("dtype", ["pl.Date", "pl.Duration", "pl.Categorical"])
    def test_temporal_and_categorical_rejected_on_2x_only(self, dtype: str) -> None:
        body = 'return df.select(pl.col("c").entropy())'
        assert _analyze(f"c: {dtype}", body, polars=POLARS_2_X).errors
        assert _analyze(f"c: {dtype}", body, polars=POLARS_1_X).errors == []

    def test_boolean_accepted_on_2x_only(self) -> None:
        body = 'return df.select(pl.col("c").entropy())'
        assert _analyze("c: pl.Boolean", body, polars=POLARS_2_X).errors == []
        assert _analyze("c: pl.Boolean", body, polars=POLARS_1_X).errors


# ---------------------------------------------------------------------------
# Annotated[pl.<Dtype>, ...] arity: polars signature x pandera strictness
# (probed matrix: polars 1.44.2 / 2.1.0 x pandera 0.33.1 / 0.35.0 / 0.36.0)
# ---------------------------------------------------------------------------
_ARITY_CASES = [
    # (annotation, {(polars, pandera): broken?})
    (
        "Annotated[pl.Array, pl.Int64, 2]",
        {"1/old": True, "1/new": False, "2/old": False, "2/new": False},
    ),
    (
        "Annotated[pl.Array, pl.Int64, 2, None]",
        {"1/old": False, "1/new": False, "2/old": True, "2/new": True},
    ),
    ("Annotated[pl.Array, pl.Int64]", {"1/old": True, "1/new": True, "2/old": True, "2/new": True}),
    (
        "Annotated[pl.Datetime, 'us']",
        {"1/old": True, "1/new": False, "2/old": True, "2/new": False},
    ),
    ("Annotated[pl.Decimal, 10]", {"1/old": True, "1/new": False, "2/old": True, "2/new": False}),
    (
        "Annotated[pl.Categorical, None]",
        {"1/old": True, "1/new": False, "2/old": False, "2/new": False},
    ),
    (
        "Annotated[pl.Categorical, None, 'lexical']",
        {"1/old": False, "1/new": False, "2/old": True, "2/new": True},
    ),
    (
        "Annotated[pl.Duration, 'ms']",
        {"1/old": False, "1/new": False, "2/old": False, "2/new": False},
    ),
    ("Annotated[pl.Int64, 3]", {"1/old": True, "1/new": True, "2/old": True, "2/new": True}),
]
_PROFILE_KEYS = {
    "1/old": (POLARS_1_X, PANDERA_PRE_0_36),
    "1/new": (POLARS_1_X, PANDERA_0_36),
    "2/old": (POLARS_2_X, PANDERA_PRE_0_36),
    "2/new": (POLARS_2_X, PANDERA_0_36),
}


class TestAnnotatedArity:
    @pytest.mark.parametrize(
        ("annotation", "key", "broken"),
        [(ann, key, broken) for ann, cells in _ARITY_CASES for key, broken in cells.items()],
    )
    def test_matrix(self, annotation: str, key: str, broken: bool) -> None:
        import ast

        from polypolarism.pandera_dtype import annotated_arity_error

        polars, pandera = _PROFILE_KEYS[key]
        node = ast.parse(annotation, mode="eval").body
        with use_profiles(polars=polars, pandera=pandera):
            detail = annotated_arity_error(node)
        assert (detail is not None) is broken, (annotation, key, detail)

    def test_lenient_message_states_range(self) -> None:
        import ast

        from polypolarism.pandera_dtype import annotated_arity_error

        node = ast.parse("Annotated[pl.Array, pl.Int64, 2, None]", mode="eval").body
        with use_profiles(polars=POLARS_2_X, pandera=PANDERA_0_36):
            detail = annotated_arity_error(node)
        assert detail is not None and "inner, shape" in detail and "width" not in detail


# ---------------------------------------------------------------------------
# is_in coercion strictness (probed 1.44.2 vs 2.1.0, literal-list elements)
# ---------------------------------------------------------------------------
class TestStrictIsIn:
    @pytest.mark.parametrize(
        ("fields", "expr"),
        [
            ("c: pl.Int64", 'pl.col("c").is_in([1.0, 2.0])'),
            ("c: pl.Float64", 'pl.col("c").is_in([1, 2])'),
            ("c: pl.UInt32", 'pl.col("c").is_in([1.5])'),
            ("c: pl.Datetime", 'pl.col("c").is_in(pl.col("u"))'),
        ],
    )
    def test_rejected_on_2x_only(self, fields: str, expr: str) -> None:
        fields += '\nu: pl.Datetime(time_zone="UTC")'
        body = f"return df.select({expr})"
        on_2x = _analyze(fields, body, polars=POLARS_2_X)
        assert any(e.startswith("[pple-incompatible-operands]") for e in on_2x.errors), on_2x.errors
        assert _analyze(fields, body, polars=POLARS_1_X).errors == []

    @pytest.mark.parametrize(
        ("fields", "expr"),
        [
            ("c: pl.Int64", 'pl.col("c").is_in([1, 2])'),
            ("c: pl.Float64", 'pl.col("c").is_in([1.0])'),
            ("c: pl.Utf8", 'pl.col("c").is_in(["a"])'),
        ],
    )
    def test_same_kind_ok(self, fields: str, expr: str) -> None:
        assert _analyze(fields, f"return df.select({expr})", polars=POLARS_2_X).errors == []


# ---------------------------------------------------------------------------
# Casts that became structural errors on 2.x (fail with strict=False too)
# ---------------------------------------------------------------------------
class TestCast2x:
    @pytest.mark.parametrize(
        ("source", "target"),
        [
            ("pl.Int64", "pl.Categorical"),
            ("pl.Float64", 'pl.Enum(["a"])'),
            ("pl.Int64", "pl.List(pl.Int64)"),
            ("pl.Utf8", "pl.List(pl.Utf8)"),
            ("pl.Boolean", "pl.List(pl.Boolean)"),
            ("pl.Utf8", "pl.Date"),
            ("pl.Utf8", "pl.Datetime"),
            ("pl.Utf8", "pl.Time"),
            ("pl.Categorical", "pl.Int64"),
            ('pl.Enum(["a"])', "pl.UInt32"),
        ],
    )
    def test_never_on_2x_only(self, source: str, target: str) -> None:
        body = f'return df.select(pl.col("c").cast({target}, strict=False))'
        on_2x = _analyze(f"c: {source}", body, polars=POLARS_2_X)
        assert any(e.startswith("[pple-invalid-cast]") for e in on_2x.errors), on_2x.errors
        on_1x = _analyze(f"c: {source}", body, polars=POLARS_1_X)
        assert not any("pple-invalid-cast" in e for e in on_1x.errors), on_1x.errors


# ---------------------------------------------------------------------------
# Decimal: rounding widens precision, // and % become valid, String + Decimal errors
# ---------------------------------------------------------------------------
class TestDecimal2x:
    @pytest.mark.parametrize(
        ("dtype", "expr", "expected_2x"),
        [
            ("pl.Decimal(10, 2)", 'pl.col("c").round(1)', "Decimal(11, 2)"),
            ("pl.Decimal(10, 2)", 'pl.col("c").round()', "Decimal(11, 2)"),
            ("pl.Decimal(10, 2)", 'pl.col("c").round(3)', "Decimal(10, 2)"),
            ("pl.Decimal(10, 2)", 'pl.col("c").floor()', "Decimal(11, 2)"),
            ("pl.Decimal(10, 0)", 'pl.col("c").ceil()', "Decimal(10, 0)"),
            ("pl.Decimal(38, 2)", 'pl.col("c").round(0)', "Decimal(38, 2)"),
        ],
    )
    def test_rounding_precision(self, dtype: str, expr: str, expected_2x: str) -> None:
        body = f"return df.select({expr})"
        assert _dtypes(_analyze(f"c: {dtype}", body, polars=POLARS_2_X)) == {"c": expected_2x}
        on_1x = _dtypes(_analyze(f"c: {dtype}", body, polars=POLARS_1_X))
        assert on_1x == {"c": dtype.removeprefix("pl.")}

    @pytest.mark.parametrize(
        ("expr", "expected_2x"),
        [
            ('pl.col("c") // pl.col("e")', "Decimal(38, 3)"),
            ('pl.col("c") % 2', "Decimal(38, 2)"),
            ('pl.col("i") // pl.col("c")', "Decimal(38, 2)"),
        ],
    )
    def test_floordiv_mod(self, expr: str, expected_2x: str) -> None:
        fields = "c: pl.Decimal(10, 2)\ne: pl.Decimal(12, 3)\ni: pl.Int64"
        body = f"return df.select(x={expr})"
        assert _dtypes(_analyze(fields, body, polars=POLARS_2_X)) == {"x": expected_2x}
        assert _analyze(fields, body, polars=POLARS_1_X).errors

    def test_string_plus_decimal(self) -> None:
        fields = "c: pl.Decimal(10, 2)\ns: pl.Utf8"
        body = 'return df.select(x=pl.col("s") + pl.col("c"))'
        assert _analyze(fields, body, polars=POLARS_2_X).errors
        assert _dtypes(_analyze(fields, body, polars=POLARS_1_X)) == {"x": "Utf8"}


class TestCumMinMaxStrings:
    @pytest.mark.parametrize("method", ["cum_max", "cum_min"])
    @pytest.mark.parametrize(("dtype", "expected"), [("pl.Utf8", "Utf8"), ("pl.Binary", "Binary")])
    def test_accepted_on_2x_only(self, method: str, dtype: str, expected: str) -> None:
        body = f'return df.select(pl.col("c").{method}())'
        assert _dtypes(_analyze(f"c: {dtype}", body, polars=POLARS_2_X)) == {"c": expected}
        assert _analyze(f"c: {dtype}", body, polars=POLARS_1_X).errors


class TestBoolIntLogic:
    @pytest.mark.parametrize(
        "expr",
        ['pl.col("b") & pl.col("i")', 'pl.col("i") | pl.lit(True)', 'pl.col("b") ^ pl.col("u")'],
    )
    def test_rejected_on_2x_only(self, expr: str) -> None:
        fields = "b: pl.Boolean\ni: pl.Int64\nu: pl.UInt8"
        body = f"return df.select(x={expr})"
        assert any(
            e.startswith("[pple-incompatible-operands]")
            for e in _analyze(fields, body, polars=POLARS_2_X).errors
        )
        assert _analyze(fields, body, polars=POLARS_1_X).errors == []

    def test_bool_bool_and_int_int_ok(self) -> None:
        fields = "b: pl.Boolean\ni: pl.Int64"
        body = 'return df.select(x=pl.col("b") & pl.col("b"), y=pl.col("i") & pl.col("i"))'
        assert _dtypes(_analyze(fields, body, polars=POLARS_2_X)) == {"x": "Boolean", "y": "Int64"}


# ---------------------------------------------------------------------------
# pl.concat(how="horizontal"): no padding on 2.x; horizontal_extend pads
# ---------------------------------------------------------------------------
class TestHorizontalConcat:
    FIELDS = "a: pl.Int64\nb: pl.Utf8"

    def test_horizontal_extend_is_horizontal(self) -> None:
        body = 'return pl.concat([df.select("a"), df.select("b")], how="horizontal_extend")'
        for profile in (POLARS_1_X, POLARS_2_X):
            a = _analyze(self.FIELDS, body, polars=profile)
            assert a.errors == []
            assert set(_dtypes(a)) == {"a", "b"}

    def test_strict_false_horizontal_removed_on_2x(self) -> None:
        body = 'return pl.concat([df.select("a"), df.select("b")], how="horizontal", strict=False)'
        on_2x = _analyze(self.FIELDS, body, polars=POLARS_2_X)
        assert any(e.startswith("[pple-removed-api]") for e in on_2x.errors), on_2x.errors
        assert _analyze(self.FIELDS, body, polars=POLARS_1_X).errors == []


# ---------------------------------------------------------------------------
# Struct arithmetic resolves per field on 2.x (probed 2.1.0)
# ---------------------------------------------------------------------------
class TestStructArithmetic2x:
    FIELDS = (
        'st: pl.Struct({"i": pl.Int64, "f": pl.Float32})\n'
        'ss: pl.Struct({"i": pl.Int64, "s": pl.Utf8})\n'
        "u: pl.UInt64\n"
        "g: pl.Float64"
    )

    @pytest.mark.parametrize(
        ("expr", "expected"),
        [
            ('pl.col("st") + 1.5', "Struct{f: Float32, i: Float64}"),
            ('pl.col("st") * 2', "Struct{f: Float32, i: Int64}"),
            ('pl.col("st") - pl.col("g")', "Struct{f: Float64, i: Float64}"),
            ('pl.col("st") / 2', "Struct{f: Float32, i: Float64}"),
            ('1 + pl.col("st")', "Struct{f: Float32, i: Int64}"),
        ],
    )
    def test_per_field(self, expr: str, expected: str) -> None:
        a = _analyze(self.FIELDS, f"return df.select(x={expr})", polars=POLARS_2_X)
        assert a.errors == []
        assert _dtypes(a) == {"x": expected}

    def test_non_numeric_field_rejected_on_2x_only(self) -> None:
        body = 'return df.select(x=pl.col("ss") + 1)'
        on_2x = _analyze(self.FIELDS, body, polars=POLARS_2_X)
        assert any(e.startswith("[pple-incompatible-operands]") for e in on_2x.errors), on_2x.errors
        assert _analyze(self.FIELDS, body, polars=POLARS_1_X).errors == []


# ---------------------------------------------------------------------------
# Grouped product on UInt128: rust panic through 2.1, fixed in polars 2.2.0
# (probed 1.44.2 / 2.1.0 panic, 2.2.0 OK). The 2.x profile follows current
# polars — no false positive (ADR-0009), silence for 2.0/2.1.
# ---------------------------------------------------------------------------
class TestUInt128GroupedProduct:
    FIELDS = "g: str\nv: pl.UInt128"

    @pytest.mark.parametrize(
        "body",
        [
            'return df.group_by("g").agg(p=pl.col("v").product())',
            'return df.select(p=pl.col("v").product().over("g"))',
        ],
    )
    def test_panic_cell_on_1x_only(self, body: str) -> None:
        on_1x = _analyze(self.FIELDS, body, polars=POLARS_1_X)
        assert any(e.startswith("[pple-groupby]") for e in on_1x.errors), on_1x.errors
        assert _analyze(self.FIELDS, body, polars=POLARS_2_X).errors == []


# ---------------------------------------------------------------------------
# polars 2.2.0 cells (probed 1.44.2 / 2.1.0 / 2.2.0). The 2.x profile follows
# the newest 2.x minor (ADR-0011), so 2.0/2.1 get silence on these cells.
# ---------------------------------------------------------------------------
class TestPolars22Cells:
    FIELDS = (
        "g: str\n"
        "s: str\n"
        "b: pl.Binary\n"
        "cp: pl.UInt32\n"
        "i8: pl.Int8\n"
        "f: pl.Float64\n"
        "bo: bool\n"
        "date: pl.Date\n"
        "dt: pl.Datetime\n"
        "tm: pl.Time\n"
        "dur: pl.Duration\n"
        "ncp: pl.Int64 = pa.Field(nullable=True)"
    )

    @pytest.mark.parametrize("profile", [POLARS_1_X, POLARS_2_X], ids=["1x", "2x"])
    @pytest.mark.parametrize(
        ("expr", "expected"),
        [
            ('pl.col("s").str.find("l")', "UInt32?"),
            ('pl.col("s").str.find_many(["l", "c"])', "List[UInt32]"),
        ],
    )
    def test_str_find_on_every_version(self, profile, expr: str, expected: str) -> None:
        a = _analyze(self.FIELDS, f"return df.select(x={expr})", polars=profile)
        assert a.errors == [] and a.warnings == [], (a.errors, a.warnings)
        assert _dtypes(a) == {"x": expected}

    @pytest.mark.parametrize(
        ("expr", "expected"),
        [
            ('pl.col("b").bin.find(b"d")', "UInt32?"),
            ('pl.col("b").bin.find_many([b"d"])', "List[UInt32]"),
            ('pl.col("cp").str.from_code_point()', "Utf8"),
            ('pl.col("i8").str.from_code_point()', "Utf8"),
            ('pl.col("ncp").str.from_code_point()', "Utf8?"),
        ],
    )
    def test_new_in_2_2(self, expr: str, expected: str) -> None:
        a = _analyze(self.FIELDS, f"return df.select(x={expr})", polars=POLARS_2_X)
        assert a.errors == [] and a.warnings == [], (a.errors, a.warnings)
        assert _dtypes(a) == {"x": expected}

    @pytest.mark.parametrize("col", ["f", "s", "bo"])
    def test_from_code_point_rejects_non_integer(self, col: str) -> None:
        body = f'return df.select(x=pl.col("{col}").str.from_code_point())'
        a = _analyze(self.FIELDS, body, polars=POLARS_2_X)
        assert any(e.startswith("[pple-wrong-namespace-dtype]") for e in a.errors), a.errors
        assert "integer" in a.errors[0]

    def test_from_code_point_absent_on_1x(self) -> None:
        # AttributeError on 1.x: the .str-on-integer error stays.
        body = 'return df.select(x=pl.col("cp").str.from_code_point())'
        a = _analyze(self.FIELDS, body, polars=POLARS_1_X)
        assert any(e.startswith("[pple-wrong-namespace-dtype]") for e in a.errors), a.errors

    @pytest.mark.parametrize(
        "body",
        [
            'return df.select(x=pl.col("bo").quantile(0.5))',
            'return df.group_by("g").agg(x=pl.col("bo").quantile(0.5))',
            'return df.select(x=pl.col("bo").quantile(0.5).over("g"))',
        ],
    )
    def test_boolean_quantile(self, body: str) -> None:
        on_2x = _analyze(self.FIELDS, body, polars=POLARS_2_X)
        assert on_2x.errors == [], on_2x.errors
        assert _dtypes(on_2x)["x"] == "Float64"
        on_1x = _analyze(self.FIELDS, body, polars=POLARS_1_X)
        assert any(e.startswith("[pple-groupby]") for e in on_1x.errors), on_1x.errors

    @pytest.mark.parametrize("col", ["date", "dt", "tm"])
    @pytest.mark.parametrize(
        "template",
        [
            'return df.group_by("g").agg(x=pl.col("{c}").sum())',
            'return df.select(x=pl.col("{c}").sum().over("g"))',
        ],
        ids=["agg", "over"],
    )
    def test_grouped_temporal_sum(self, col: str, template: str) -> None:
        body = template.format(c=col)
        on_2x = _analyze(self.FIELDS, body, polars=POLARS_2_X)
        assert any(e.startswith("[pple-groupby]") for e in on_2x.errors), on_2x.errors
        if template.startswith("return df.group_by"):
            # 1.x grouped agg: accepted with the all-null advisory (issue #91).
            on_1x = _analyze(self.FIELDS, body, polars=POLARS_1_X)
            assert on_1x.errors == [], on_1x.errors
            assert any(w.startswith("[pplw-all-null-aggregation]") for w in on_1x.warnings)

    @pytest.mark.parametrize("fn", ["std", "var"])
    def test_grouped_temporal_std_var_still_all_null_on_2x(self, fn: str) -> None:
        # Unchanged in 2.2.0 (probed): only sum moved to raising.
        body = f'return df.group_by("g").agg(x=pl.col("date").{fn}())'
        a = _analyze(self.FIELDS, body, polars=POLARS_2_X)
        assert a.errors == [], a.errors
        assert any(w.startswith("[pplw-all-null-aggregation]") for w in a.warnings)


@pytest.mark.parametrize(
    ("fields", "expr"),
    [
        ("b: pl.Binary", 'pl.col("b").bin.find(b"a")'),
        ("b: pl.Binary", 'pl.col("b").bin.find_many([b"a"])'),
        ("s: str", 'pl.col("s").str.from_code_point()'),
    ],
)
def test_methods_added_in_2_2_absent_on_1x(fields: str, expr: str) -> None:
    a = _analyze(fields, f"return df.select(x={expr})", polars=POLARS_1_X)
    assert len(a.errors) == 1 and a.errors[0].startswith("[pple-removed-api]"), a.errors
    assert "added in polars 2.2.0" in a.errors[0]
    assert a.warnings == []
