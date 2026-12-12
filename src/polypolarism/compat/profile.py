"""Version profiles: which polars / pandera behavior the analyzer assumes.

polypolarism supports two polars majors (1.x and 2.x, ADR-0011) whose
semantics diverge on a handful of probed cells — the signed x ``UInt64``
supertype, removed methods, newly-raising operations. Each divergence is a
named field on :class:`PolarsProfile` (or :class:`PanderaProfile` for the
pandera side), so call sites read as the behavior they branch on rather
than as version arithmetic.

The active profiles live in a :class:`~contextvars.ContextVar`: the CLI
selects them from the detected versions (``version_check.detect_versions``)
and wraps the whole run in :func:`use_profiles`; library callers that never
select one get :data:`DEFAULT_POLARS_PROFILE` / :data:`DEFAULT_PANDERA_PROFILE`
— the newest supported behavior.
"""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass

from polypolarism.version_check import DetectedVersion, Version, VersionInfo


@dataclass(frozen=True)
class PolarsProfile:
    """Polars behavior knobs. Every field is a probed 1.x -> 2.x divergence
    (ground truth: polars 1.44.2 vs 2.1.0)."""

    name: str
    major: int
    # Signed int (<= 64 bit) x UInt64 supertype: Float64 on 1.x, Int128 on
    # 2.x — arithmetic, when/then, concat and unpivot alike.
    signed_uint64_supertype_int128: bool
    # ``is_in`` coercion is strict on 2.x: an integer column against a float
    # collection (and vice versa), Decimal against float, and naive vs
    # tz-aware Datetime raise InvalidOperationError. Decimal against an
    # integer collection, which 1.x rejected, is accepted.
    strict_is_in: bool
    # ``struct.rename_fields`` with a name count different from the struct's
    # field count raises SchemaError on 2.x (1.x truncated / ignored extras).
    rename_fields_exact_count: bool
    # ``std`` / ``rolling_std`` on Duration: supported on 1.x, removed on 2.x.
    duration_std: bool
    # ``log`` / ``log10`` / ``log1p`` / ``exp`` on a non-numeric receiver:
    # Float64 on 1.x (values cast), InvalidOperationError on 2.x; ``entropy``
    # rejects temporal / Categorical receivers on 2.x but accepts Boolean.
    strict_float_math_receivers: bool
    # ``&`` / ``|`` / ``^`` between Boolean and an integer: integer result on
    # 1.x, ComputeError on 2.x.
    strict_bool_int_logic: bool
    # Decimal ``round`` / ``floor`` / ``ceil`` widen precision by one, and a
    # cumulative sum widens to the maximum precision (38), on 2.x.
    decimal_widening: bool
    # Decimal arithmetic matrix: ``//`` and ``%`` raise on 1.x but yield
    # Decimal(38, s) on 2.x; ``String + Decimal`` concatenates on 1.x but
    # raises on 2.x.
    decimal_arith_2x: bool
    # Casts that fail in both strict modes on 2.x only: numeric ->
    # Categorical / Enum, Categorical / Enum -> integer, flat scalar -> List,
    # String -> Date / Datetime / Time.
    strict_casts_2x: bool
    # Struct x numeric arithmetic resolves each field's own supertype on 2.x
    # (1.x picked one dtype for the whole struct); non-numeric fields raise.
    struct_arith_per_field: bool
    # ``cum_max`` / ``cum_min`` accept String and Binary on 2.x.
    cum_minmax_strings: bool
    # Grouped ``product`` on UInt128 (``group_by().agg`` / ``over``) panics
    # in rust through polars 2.1; fixed in 2.2.0. The 2.x profile follows
    # current polars (ADR-0009), so 2.0/2.1 users get silence, not an error.
    uint128_grouped_product_panics: bool
    # New in polars 2.2.0 (probed): ``str.from_code_point`` on an integer
    # receiver -> String, and ``bin.find`` / ``bin.find_many``.
    str_from_code_point: bool
    bin_find: bool
    # ``quantile`` on Boolean -> Float64 in every expression context on 2.2.0 (1.x and
    # 2.1 raise in select and yield an all-null Boolean when grouped).
    boolean_quantile_float64: bool
    # Grouped ``sum`` on Date / Datetime / Time raises on 2.2.0 like the
    # select form (1.x and 2.1 yield an all-null column).
    grouped_temporal_sum_raises: bool
    # Methods removed in 2.0 (``melt``, ``with_row_count``,
    # ``cat.get_categories`` ...); calling one is an AttributeError.
    removed_2_0_methods: bool


POLARS_1_X = PolarsProfile(
    name="1.x",
    major=1,
    signed_uint64_supertype_int128=False,
    strict_is_in=False,
    rename_fields_exact_count=False,
    duration_std=True,
    strict_float_math_receivers=False,
    strict_bool_int_logic=False,
    decimal_widening=False,
    decimal_arith_2x=False,
    strict_casts_2x=False,
    struct_arith_per_field=False,
    cum_minmax_strings=False,
    uint128_grouped_product_panics=True,
    str_from_code_point=False,
    bin_find=False,
    boolean_quantile_float64=False,
    grouped_temporal_sum_raises=False,
    removed_2_0_methods=False,
)

POLARS_2_X = PolarsProfile(
    name="2.x",
    major=2,
    signed_uint64_supertype_int128=True,
    strict_is_in=True,
    rename_fields_exact_count=True,
    duration_std=False,
    strict_float_math_receivers=True,
    strict_bool_int_logic=True,
    decimal_widening=True,
    decimal_arith_2x=True,
    strict_casts_2x=True,
    struct_arith_per_field=True,
    cum_minmax_strings=True,
    uint128_grouped_product_panics=False,
    str_from_code_point=True,
    bin_find=True,
    boolean_quantile_float64=True,
    grouped_temporal_sum_raises=True,
    removed_2_0_methods=True,
)


@dataclass(frozen=True)
class PanderaProfile:
    """Pandera behavior knobs."""

    name: str
    # pandera >= 0.36 (unionai-oss/pandera#2625) only requires the dtype
    # constructor's *required* parameters in ``Annotated[pl.<Dtype>, ...]``
    # metadata; older releases demand every parameter, defaults included.
    annotated_optional_params: bool


PANDERA_PRE_0_36 = PanderaProfile(name="<0.36", annotated_optional_params=False)
PANDERA_0_36 = PanderaProfile(name=">=0.36", annotated_optional_params=True)

# Undetected versions assume the newest supported behavior (ADR-0011).
DEFAULT_POLARS_PROFILE = POLARS_2_X
DEFAULT_PANDERA_PROFILE = PANDERA_0_36


def polars_profile_for(version: Version | None) -> PolarsProfile:
    if version is None:
        return DEFAULT_POLARS_PROFILE
    return POLARS_1_X if version.major < 2 else POLARS_2_X


def pandera_profile_for(version: Version | None) -> PanderaProfile:
    if version is None:
        return DEFAULT_PANDERA_PROFILE
    return PANDERA_PRE_0_36 if version < Version(0, 36, 0) else PANDERA_0_36


def _version_of(detected: DetectedVersion | None) -> Version | None:
    return detected.version if detected is not None else None


def profiles_for(info: VersionInfo) -> tuple[PolarsProfile, PanderaProfile]:
    """Profiles matching detected versions; undetected packages get the default."""
    return (
        polars_profile_for(_version_of(info.polars)),
        pandera_profile_for(_version_of(info.pandera)),
    )


_ACTIVE: ContextVar[tuple[PolarsProfile, PanderaProfile]] = ContextVar(
    "polypolarism_profiles", default=(DEFAULT_POLARS_PROFILE, DEFAULT_PANDERA_PROFILE)
)


def polars_profile() -> PolarsProfile:
    """The polars profile the current analysis assumes."""
    return _ACTIVE.get()[0]


def pandera_profile() -> PanderaProfile:
    """The pandera profile the current analysis assumes."""
    return _ACTIVE.get()[1]


@contextmanager
def use_profiles(
    polars: PolarsProfile | None = None, pandera: PanderaProfile | None = None
) -> Iterator[None]:
    """Run the enclosed analysis under the given profiles (``None`` keeps the
    currently active one)."""
    cur_polars, cur_pandera = _ACTIVE.get()
    token = _ACTIVE.set((polars or cur_polars, pandera or cur_pandera))
    try:
        yield
    finally:
        _ACTIVE.reset(token)
