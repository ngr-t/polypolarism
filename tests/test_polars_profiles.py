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

    @pytest.mark.parametrize(("profile", "expected"), [(POLARS_1_X, "Float64"), (POLARS_2_X, "Int128")])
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
            'return df.lazy().fetch(1)',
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
            'return df.lazy().collect(streaming=True)',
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
