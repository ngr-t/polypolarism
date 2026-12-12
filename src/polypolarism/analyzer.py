"""AST analysis and data flow tracking."""

from __future__ import annotations

import ast
import copy
import re
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

from polypolarism.compat.polars_api import (
    ADDED_METHODS,
    AGG_SHORTHAND_NAMES,
    ARR_NAMESPACE_ELEMENT_RETURN,
    ARR_NAMESPACE_PRESERVING,
    ARR_NAMESPACE_RETURN,
    ARR_NAMESPACE_TO_LIST,
    BIN_NAMESPACE_RETURN,
    BIN_NAMESPACE_RETURN_2_2,
    CAT_NAMESPACE_RETURN,
    CONTAINER_AGG_METHODS,
    DECIMAL_DEFAULT,
    DT_NAMESPACE_PRESERVING,
    DT_NAMESPACE_RETURN,
    DTYPE_NAME_MAP,
    EAGER_FRAME_RETURNING_METHODS,
    EAGER_ONLY_METHODS,
    EAGER_READ_FUNCTIONS,
    IDENTITY_FRAME_METHODS,
    LAZY_FRAME_RETURNING_METHODS,
    LAZY_ONLY_METHODS,
    LAZY_SCAN_FUNCTIONS,
    LIST_NAMESPACE_ELEMENT_RETURN,
    LIST_NAMESPACE_PRESERVING,
    REMOVED_2_0_JOIN_HOW,
    REMOVED_2_0_KWARGS,
    REMOVED_2_0_METHODS,
    STR_NAMESPACE_RETURN,
    TIME_UNITS,
    ContainerAggInvalid,
    agg_function_for,
    canonicalize_method,
    coarser_time_unit,
    container_agg_return,
    parse_array_shape,
    parse_datetime_call,
    parse_decimal_call,
    parse_duration_call,
    parse_enum_call,
    time_unit_refines,
)
from polypolarism.compat.profile import polars_profile
from polypolarism.diagnostics import (
    ALL_NULL_AGGREGATION,
    ANNOTATION_CONFLICT,
    BROKEN_SCHEMA_ANNOTATION,
    COLUMN_NAME_COLLISION,
    COLUMN_NOT_FOUND,
    CONCAT_MISMATCH,
    DATA_DEPENDENT_SCHEMA,
    DUPLICATE_COLUMN,
    EAGER_LAZY_MISMATCH,
    EAGER_ONLY_METHOD,
    EXPLODE,
    GROUPBY,
    IGNORED_CAST,
    INCOMPATIBLE_OPERANDS,
    INVALID_CAST,
    JOIN_KEY,
    LAZY_ONLY_METHOD,
    LIST_LITERAL_MISUSE,
    MISSING_RETURN_DTYPE,
    NON_BOOLEAN_PREDICATE,
    NON_NUMERIC_OPERAND,
    REMOVED_API,
    ROWPOLY_NOT_PRESERVED,
    ROWPOLY_NOT_THREADED,
    UNBACKED_NARROWING,
    UNDECLARED_COLUMN,
    UNKNOWN_FUNCTION,
    UNKNOWN_SCHEMA,
    UNMODELED_METHOD,
    UNPIVOT,
    UNRECOGNIZED_ANNOTATION,
    UNRESOLVED_PIPE,
    UNTYPED_CALLABLE,
    WRONG_NAMESPACE_DTYPE,
    TaggedError,
    parse_type_ignore,
    tag,
    tagged_error,
)
from polypolarism.expr_infer import (
    ColumnNotFoundError,
    TypePromotionError,
    TypeUnificationError,
    infer_col,
    infer_lit,
    infer_shift_fill,
    promote_types,
    supertype,
    unify_types,
)
from polypolarism.ops.groupby import (
    AggExpr,
    AggFunction,
    GroupByTypeError,
    grouped_agg_always_null,
    grouped_agg_panics,
    infer_agg_result_type,
    infer_groupby_result,
)
from polypolarism.ops.join import JoinError, JoinHow, infer_join
from polypolarism.ops.reshape import (
    ReshapeError,
    concat_diagonal,
    concat_horizontal,
    concat_vertical,
)
from polypolarism.ops.reshape import (
    unpivot as infer_unpivot,
)
from polypolarism.pandera_annotation import (
    bare_frame_annotation,
    extract_dataframe_annotation,
    frame_annotation_schema_name,
)
from polypolarism.pandera_schema import (
    SchemaRegistry,
    collect_imported_function_defs,
    collect_schemas,
    collect_schemas_with_imports,
)
from polypolarism.types import (
    FLOAT_DTYPES,
    INTEGER_DTYPES,
    NUMERIC_DTYPES,
    Array,
    Binary,
    Boolean,
    Categorical,
    ColumnSpec,
    DataType,
    DataTypeGroup,
    Date,
    Datetime,
    Decimal,
    Duration,
    Enum,
    Float16,
    Float32,
    Float64,
    FrameType,
    Int8,
    Int16,
    Int32,
    Int64,
    Int128,
    Null,
    Nullable,
    RowVar,
    Span,
    Struct,
    Time,
    UInt8,
    UInt16,
    UInt32,
    UInt64,
    UInt128,
    Unknown,
    Utf8,
    render_dtype_annotation,
)
from polypolarism.types import (
    List as ListT,
)


class AnalysisError(Exception):
    """Error during analysis."""

    pass


# Frame method classification — the polars surface knowledge ("which
# methods exist on which frame type, and which preserve shape") lives in
# ``compat.polars_api``. These local aliases keep the existing call sites
# legible.
_IDENTITY_FRAME_METHODS = IDENTITY_FRAME_METHODS
_LAZY_ONLY_METHODS = LAZY_ONLY_METHODS
_EAGER_ONLY_METHODS = EAGER_ONLY_METHODS
_EAGER_FRAME_RETURNING_METHODS = EAGER_FRAME_RETURNING_METHODS
_LAZY_FRAME_RETURNING_METHODS = LAZY_FRAME_RETURNING_METHODS


# Map ``pl.<Name>`` attribute references to our DataType. Single source of
# truth lives in ``compat.polars_api``; aliased here so existing call sites
# keep their familiar name. Parametrized dtypes (``Datetime``, ``Duration``,
# ``Decimal``) are still handled via Call form below.
_PL_DTYPE_NAME_MAP: dict[str, DataType] = DTYPE_NAME_MAP


# ``pl.<name>(col)`` top-level aggregation shorthand — equivalent to
# ``pl.col(col).<name>()``. Lookup goes through ``compat.polars_api`` so
# the analyzer and the dispatch tables share one source of truth. The
# strict subset of names polars exposes as ``pl.<name>("col")`` (i.e.
# everything in AGG_NAME_MAP minus ``list``, ``quantile``, ``product``)
# lives in ``AGG_SHORTHAND_NAMES``.
def _pl_agg_shorthand(name: str) -> AggFunction | None:
    if name not in AGG_SHORTHAND_NAMES:
        return None
    return agg_function_for(name)


def _resolve_pl_dtype(node: ast.expr) -> DataType | None:
    """Resolve an AST node referring to a Polars dtype literal (``pl.Int32`` etc.)."""
    # Bare ``pl.Int32``
    if isinstance(node, ast.Attribute):
        if isinstance(node.value, ast.Name) and node.value.id == "pl":
            return _PL_DTYPE_NAME_MAP.get(node.attr)
    # Parametric form like ``pl.Datetime("us", "UTC")`` — keep simple.
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
        if isinstance(node.func.value, ast.Name) and node.func.value.id == "pl":
            # ``pl.List(pl.Int64)`` — resolve the element dtype recursively;
            # an unresolvable element degrades to List[Unknown].
            if node.func.attr == "List" and node.args:
                element = _resolve_pl_dtype(node.args[0])
                return ListT(element if element is not None else Unknown())
            # ``pl.Array(pl.Int64, 3)`` — same recursion; the width is
            # tracked (backlog C-7), non-literal/multi-dim shapes -> None.
            if node.func.attr == "Array" and node.args:
                element = _resolve_pl_dtype(node.args[0])
                return Array(element if element is not None else Unknown(), parse_array_shape(node))
            # ``pl.Decimal(p, s)`` preserves precision/scale (issue #38);
            # omitted args take polars' defaults. Non-literal args are
            # unknowable — return unresolved (None) rather than fabricating
            # the bare default, which would be a false-positive trap.
            if node.func.attr == "Decimal":
                return parse_decimal_call(node)
            # ``pl.Datetime("us", "UTC")`` preserves the time unit and zone
            # (shared parser in compat; issues #50/#66). A non-literal
            # argument is unknowable — unresolved (None), like Decimal above.
            if node.func.attr == "Datetime":
                return parse_datetime_call(node)
            # ``pl.Duration("ms")`` preserves the time unit (issue #66).
            if node.func.attr == "Duration":
                return parse_duration_call(node)
            # ``pl.Enum(["a", "b"])`` preserves the ordered category tuple
            # (issue #67). A non-literal category list still provably
            # constructs SOME Enum — categories=None, the checker wildcard.
            if node.func.attr == "Enum":
                return parse_enum_call(node)
            return _PL_DTYPE_NAME_MAP.get(node.func.attr)
    return None


# Python builtin type names accepted as dtypes in ``schema=`` dicts
# (``pl.DataFrame({...}, schema={"a": int})``).
_PY_BUILTIN_DTYPE_MAP: dict[str, DataType] = {
    "int": Int64(),
    "float": Float64(),
    "str": Utf8(),
    "bool": Boolean(),
}


# Eager range constructors usable as ``pl.DataFrame({...})`` dict values:
# ``pl.<name>(..., eager=True)`` produces a Series of a fixed dtype.
# ``datetime_range`` is argument-dependent (tz / unit) and resolved by the
# dedicated branch in ``_frame_literal_value_dtype``; the entry documents
# the no-argument default.
_RANGE_CONSTRUCTOR_DTYPES: dict[str, DataType] = {
    "date_range": Date(),
    "datetime_range": Datetime(),
    "time_range": Time(),
    "int_range": Int64(),
}


def _datetime_range_unit(node: ast.Call) -> str | None:
    """Time unit of ``pl.datetime_range(...)`` (issue #66).

    The ``time_unit=`` keyword wins; otherwise polars derives ns from an
    interval string containing "ns" and defaults to us (probed 1.41.2:
    ``interval="1500ns"`` -> ns; ``"1us"`` / ``"1h"`` / the default
    ``"1d"`` -> us). ``None`` means a non-literal argument made the unit
    statically unknowable.
    """
    for kw in node.keywords:
        if kw.arg == "time_unit":
            if isinstance(kw.value, ast.Constant):
                if kw.value.value is None:
                    break  # explicit None — the interval decides
                if isinstance(kw.value.value, str) and kw.value.value in TIME_UNITS:
                    return kw.value.value
            return None
    interval_node: ast.expr | None = node.args[2] if len(node.args) > 2 else None
    for kw in node.keywords:
        if kw.arg == "interval":
            interval_node = kw.value
    if interval_node is None:
        return "us"
    interval = _str_constant(interval_node)
    if interval is None:
        return None  # a variable / timedelta object — unknowable
    return "ns" if "ns" in interval else "us"


def _resolve_schema_dtype(node: ast.expr) -> DataType:
    """Resolve one dtype value of a ``schema=`` / ``schema_overrides=`` dict.

    Accepts the polars dtype literals handled by ``_resolve_pl_dtype`` plus
    the python builtins ``int``/``float``/``str``/``bool``. Anything else
    (variables, exotic dtypes) degrades to ``Unknown`` — the column still
    registers under its declared name.
    """
    resolved = _resolve_pl_dtype(node)
    if resolved is not None:
        return resolved
    if isinstance(node, ast.Name):
        builtin = _PY_BUILTIN_DTYPE_MAP.get(node.id)
        if builtin is not None:
            return builtin
    return Unknown()


def _unify_literal_values(values: list[object]) -> DataType:
    """Fold ``infer_lit`` over python literal values with ``unify_types``.

    Empty list → ``Null`` (polars' deterministic type for ``[]``; issue #101).
    Non-literal or non-unifiable values → ``Unknown``.
    """
    if not values:
        return Null()
    unified: DataType | None = None
    for value in values:
        if value is not None and not isinstance(value, (bool, int, float, str, bytes)):
            return Unknown()
        elem = infer_lit(value)
        if unified is None:
            unified = elem
            continue
        try:
            unified = unify_types(unified, elem)
        except TypeUnificationError:
            return Unknown()
    assert unified is not None
    return unified


def _frame_literal_value_dtype(
    node: ast.expr,
    lookup_const: Callable[[str], str | list[str] | int | None] | None = None,
) -> DataType:
    """Per-column dtype for one value of a ``pl.DataFrame({...})`` data dict.

    - list/tuple of constants → element dtypes folded with ``unify_types``
      (``[1, None]`` → ``Nullable[Int64]``); empty or any non-constant /
      non-unifiable element → ``Unknown``.
    - a ``Name`` bound to a string(-list) constant (issue #39): resolved
      through ``lookup_const`` — a ``list[str]`` value behaves like the
      equivalent list literal, a ``str`` like the broadcast scalar. Other
      constant kinds (ints, recorded for backlog B-5) stay ``Unknown``.
    - recognised eager range constructors (``pl.date_range(...)`` etc.)
      → their fixed Series dtype.
    - a bare scalar constant (broadcast) → ``infer_lit``.
    - anything else → ``Unknown``.
    """
    if isinstance(node, (ast.List, ast.Tuple)):
        if not all(isinstance(elt, ast.Constant) for elt in node.elts):
            return Unknown()
        return _unify_literal_values(
            [elt.value for elt in node.elts if isinstance(elt, ast.Constant)]
        )

    if isinstance(node, ast.Name) and lookup_const is not None:
        const_val = lookup_const(node.id)
        if isinstance(const_val, str):
            return infer_lit(const_val)
        if isinstance(const_val, list):
            return _unify_literal_values(list(const_val))
        return Unknown()

    if (
        isinstance(node, ast.Call)
        and isinstance(node.func, ast.Attribute)
        and isinstance(node.func.value, ast.Name)
        and node.func.value.id == "pl"
    ):
        range_dtype = _RANGE_CONSTRUCTOR_DTYPES.get(node.func.attr)
        if range_dtype is not None:
            # ``pl.datetime_range(..., time_zone="UTC", eager=True)`` is
            # probed to yield a tz-aware Series (issue #50 collateral),
            # with the unit from ``time_unit=`` / the interval (issue #66).
            # A non-literal time_zone / time_unit / interval is unknowable
            # -> Unknown.
            if node.func.attr == "datetime_range":
                tz: str | None = None
                for kw in node.keywords:
                    if kw.arg == "time_zone":
                        if isinstance(kw.value, ast.Constant):
                            if isinstance(kw.value.value, str):
                                tz = kw.value.value
                                continue
                            if kw.value.value is None:
                                continue
                        return Unknown()
                unit = _datetime_range_unit(node)
                if unit is None:
                    return Unknown()
                return Datetime(tz=tz, unit=unit)
            return range_dtype

    if isinstance(node, ast.Constant) and (
        node.value is None or isinstance(node.value, (bool, int, float, str, bytes))
    ):
        return infer_lit(node.value)

    return Unknown()


def _base_is_unknown(dtype: DataType) -> bool:
    """True when the dtype (after Nullable unwrap) is Unknown."""
    inner = dtype.inner if isinstance(dtype, Nullable) else dtype
    return isinstance(inner, Unknown)


def _all_null_agg_warning(func: AggFunction, receiver: DataType) -> str:
    """pplw-all-null-aggregation text for a probed grouped all-null aggregation cell (issue #91).

    The grouped reduction SUCCEEDS at runtime — unlike its select-context
    twin, which raises — but every output value is null regardless of the
    input, which is never what the author meant.
    """
    return tag(
        ALL_NULL_AGGREGATION,
        f"{func.name.lower()} on {receiver} in a grouped context always yields "
        f"an all-null column (probed; the same reduction raises in a plain "
        f"select) — this is probably not intended",
    )


def _unmodeled_method_warning(call_desc: str, *, frame: bool = False) -> str:
    """pplw-unmodeled-method text for an unmodeled method call (backlog B-4 / N-3).

    Emitted only when the receiver was precisely known — the call is the
    exact point where inference gives up and downstream checks weaken.
    The ``frame`` variant covers frame-level methods, where the whole
    variable untracks (and a ``.cast(...)`` cannot repair it — only a
    schema validation can).
    """
    if frame:
        return tag(
            UNMODELED_METHOD,
            f"`{call_desc}` is not modeled by polypolarism — the frame's "
            f"schema is no longer tracked and downstream checks go silent. "
            f"Validate the result against a schema "
            f"(`Schema.validate(...)`) to keep checking precise.",
        )
    return tag(
        UNMODELED_METHOD,
        f"`{call_desc}` is not modeled by polypolarism — the result dtype "
        f"degrades to Unknown and downstream dtype checks weaken. Pin the "
        f"dtype with `.cast(...)` after the call, or validate the frame "
        f"against a schema, to keep checking precise.",
    )


def _wrap_nullable_if_any(result: DataType, operands: list[DataType]) -> DataType:
    """Wrap ``result`` in Nullable when any operand is Nullable (or Null).

    Elementwise operations propagate nulls: if any input value can be
    null, the output value can be null (``null > 0`` is null, ``1 + null``
    is null, ...). Already-Nullable results are returned unchanged.
    """
    if isinstance(result, Nullable):
        return result
    if any(isinstance(t, (Nullable, Null)) for t in operands):
        return Nullable(result)
    return result


# ---- binary-arithmetic dtype rules (issue #30) ------------------------------
#
# Classification of ``left <op> right`` over the dtypes whose arithmetic we
# fully understand: numeric ∪ {Utf8, Boolean, Date, Datetime, Time, Duration}
# plus a dedicated Decimal arm (issue #52, ``_decimal_arith``). Verified
# against polars 1.41.2 by driving the full dtype x op product through
# ``df.select`` (table in TestArithmeticIncompatibleDtypes). Anything outside
# this set keeps the legacy silent fallback — false positives are worse than
# false negatives here.

# Sentinel: both operand bases are understood and polars rejects the pair+op
# at runtime (InvalidOperationError) — report pple-incompatible-operands.
_ARITH_INVALID = object()

# ``list.<agg>`` reductions that return null for an empty sub-list (issue #130).
# ``sum`` (empty -> 0) and ``len`` are excluded — they stay non-null.
_LIST_AGG_EMPTY_NULLABLE = frozenset({"min", "max", "mean", "median", "std", "var"})

# Patito-only ``Model.validate`` keyword arguments that relax the default
# strict/complete semantics (issue #150). Pandera's ``validate`` has none of
# these, so they are honoured only for Patito schemas.
_PATITO_VALIDATE_FLAGS = frozenset(
    {"allow_superfluous_columns", "drop_superfluous_columns", "allow_missing_columns"}
)

_OP_SYMBOLS: dict[type[ast.operator], str] = {
    ast.Add: "+",
    ast.Sub: "-",
    ast.Mult: "*",
    ast.Div: "/",
    ast.FloorDiv: "//",
    ast.Mod: "%",
    ast.Pow: "**",
}


def _arith_category(dtype: DataType) -> str | None:
    """Category of a (Nullable-unwrapped) dtype for arithmetic classification.

    ``None`` means the dtype is outside the fully-understood set (Unknown,
    Categorical, List, ...) and the caller must stay silent. Decimal is
    resolved by ``_decimal_arith`` before this classification runs.
    """
    if type(dtype) in NUMERIC_DTYPES:
        return "num"
    if isinstance(dtype, Utf8):
        return "str"
    if isinstance(dtype, Boolean):
        return "bool"
    if isinstance(dtype, Date):
        return "date"
    if isinstance(dtype, Datetime):
        return "datetime"
    if isinstance(dtype, Time):
        return "time"
    if isinstance(dtype, Duration):
        return "dur"
    return None


def _promote_or_none(left: DataType, right: DataType) -> DataType | None:
    """``promote_types`` that degrades to the legacy fallback instead of raising.

    ``expr_infer.promote_types`` only knows Int32/Int64/Float32/Float64;
    exotic numerics (Int8, UInt*, Float16, ...) raise TypePromotionError.
    Those are still *valid* polars arithmetic, so return ``None`` to let the
    caller keep the historical keep-left-dtype behaviour.
    """
    try:
        return promote_types(left, right)
    except TypePromotionError:
        return None


def _numeric_arith(
    op: ast.operator, left: DataType, lcat: str, right: DataType, rcat: str
) -> DataType | object | None:
    """Arithmetic where both operands are numeric or Boolean."""
    if isinstance(op, ast.Div):
        # True division yields Float64 — except Float32 / Float32, which keeps
        # Float32 (probed 1.41.2; issue #135). Any other operand (a wider
        # float, an int, or a bool) widens the result to Float64.
        if isinstance(left, Float32) and isinstance(right, Float32):
            return Float32()
        return Float64()
    if isinstance(op, ast.Pow):
        # ``**`` rejects bool as base or exponent.
        if "bool" in (lcat, rcat):
            return _ARITH_INVALID
        return _promote_or_none(left, right)
    if not isinstance(op, (ast.Add, ast.Sub, ast.Mult, ast.FloorDiv, ast.Mod)):
        return None  # << >> @ ... — not polars expression arithmetic.
    if lcat == "bool" and rcat == "bool":
        # Only ``+`` is defined on a pair of Booleans (count of trues).
        return UInt32() if isinstance(op, ast.Add) else _ARITH_INVALID
    if lcat == "bool":
        return right  # bool acts as an int — numeric operand's dtype wins
    if rcat == "bool":
        return left
    # Both operands numeric: follow polars' probed common-supertype lattice
    # over the full integer/float width matrix (issue #127). ``+ - * // %``
    # all agree on it (probed 1.41.2). This replaces the old keep-left
    # fallback, which was wrong for 26/32 mixed-sign and every narrow
    # same-sign pair. Unprobed widths (Float16/UInt128) come back Unknown —
    # honest degradation rather than an invented dtype. (``**`` keeps the
    # base dtype and is handled by its own branch above.)
    result = supertype(left, right)
    return result if result is not None else _promote_or_none(left, right)


def _datetime_plus_duration(dt: Datetime, dur: Duration) -> Datetime:
    """``Datetime ± Duration`` keeps the Datetime's tz; mixed units resolve
    to the coarser one (probed: Datetime[us] + Duration[ms] -> Datetime[ms],
    every unit pair, both operand orders)."""
    return Datetime(tz=dt.tz, unit=coarser_time_unit(dt.unit, dur.unit))


def _temporal_arith(
    op: ast.operator, left: DataType, lcat: str, right: DataType, rcat: str
) -> DataType | object | None:
    """Arithmetic where at least one operand is Date/Datetime/Time/Duration.

    The non-temporal side can only be numeric or Boolean here (string pairs
    are resolved before this is called). Time units (issue #66) follow the
    probed mixed-unit rule: the coarser operand unit wins; ``Date`` carries
    no unit and adopts the other operand's (Date - Date is ``us``,
    Time - Time is ``ns`` — both probed on 1.41.2).
    """
    if isinstance(op, ast.Add):
        if lcat == "date" and rcat == "dur" or lcat == "dur" and rcat == "date":
            return Date()
        if lcat == "datetime" and rcat == "dur":
            assert isinstance(left, Datetime) and isinstance(right, Duration)
            return _datetime_plus_duration(left, right)
        if lcat == "dur" and rcat == "datetime":
            assert isinstance(left, Duration) and isinstance(right, Datetime)
            return _datetime_plus_duration(right, left)
        if lcat == "dur" and rcat == "dur":
            assert isinstance(left, Duration) and isinstance(right, Duration)
            return Duration(unit=coarser_time_unit(left.unit, right.unit))
        return _ARITH_INVALID  # Time+Duration errors too (verified)
    if isinstance(op, ast.Sub):
        if lcat in ("date", "datetime") and rcat in ("date", "datetime"):
            # Two Datetimes must agree on tz (probed: aware - naive and
            # UTC - Asia/Tokyo both raise SchemaError; issue #50). Date vs
            # tz-aware Datetime is probed-valid in either order.
            if isinstance(left, Datetime) and isinstance(right, Datetime):
                if left.tz != right.tz:
                    return _ARITH_INVALID
                return Duration(unit=coarser_time_unit(left.unit, right.unit))
            # Date x Datetime[u] (either order) -> Duration[u]; Date x Date
            # -> Duration[us] (both probed).
            if isinstance(left, Datetime):
                return Duration(unit=left.unit)
            if isinstance(right, Datetime):
                return Duration(unit=right.unit)
            return Duration(unit="us")
        if lcat == "time" and rcat == "time":
            return Duration(unit="ns")  # Time is ns-based (probed)
        if lcat == "date" and rcat == "dur":
            return Date()
        if lcat == "datetime" and rcat == "dur":
            assert isinstance(left, Datetime) and isinstance(right, Duration)
            return _datetime_plus_duration(left, right)
        if lcat == "dur" and rcat == "dur":
            assert isinstance(left, Duration) and isinstance(right, Duration)
            return Duration(unit=coarser_time_unit(left.unit, right.unit))
        return _ARITH_INVALID  # Duration-Date, Time-Duration, ... all error
    if isinstance(op, ast.Mult):
        if (lcat, rcat) in (("dur", "num"), ("num", "dur")):
            return left if lcat == "dur" else right  # unit preserved (probed)
        return _ARITH_INVALID  # Duration*bool and Duration*Duration error
    if isinstance(op, ast.Div):
        if lcat == "dur" and rcat == "num":
            return left  # unit preserved (probed)
        if lcat == "dur" and rcat == "dur":
            return Float64()
        return _ARITH_INVALID  # num/Duration, Duration/bool, Date/... error
    if isinstance(op, (ast.FloorDiv, ast.Mod, ast.Pow)):
        # No temporal operand supports // % ** — even Duration // int errors.
        return _ARITH_INVALID
    return None


# Float widths for the Decimal arm — every width (incl. Float16) was probed
# to behave identically against Decimal.
_DECIMAL_FLOAT_PARTNERS = (Float16, Float32, Float64)

# The four operators that keep a Decimal result against Decimal/int/Null.
_DECIMAL_KEEPING_OPS = (ast.Add, ast.Sub, ast.Mult, ast.Div)


def _decimal_arith(op: ast.operator, left: DataType, right: DataType) -> DataType | object | None:
    """Arithmetic where at least one Nullable-unwrapped operand is Decimal.

    Probed on polars 1.41.2 over Decimal x {Decimal, every int width incl.
    128-bit, every float width incl. Float16, Boolean, Utf8, Null literal,
    Date/Datetime/Time/Duration, Categorical, Enum, List} with all seven
    operators in both operand orders (issue #52). Eager results and
    ``LazyFrame.collect()`` agree on every cell; the lazy
    ``collect_schema()`` reports a stale pre-growth precision for
    Decimal x int and Decimal x Null cells — polypolarism claims the
    materialized dtype.
    """
    if not isinstance(op, (ast.Add, ast.Sub, ast.Mult, ast.Div, ast.FloorDiv, ast.Mod, ast.Pow)):
        return None  # << >> @ ... — not polars expression arithmetic.
    if isinstance(left, Decimal) and isinstance(right, Decimal):
        if isinstance(op, _DECIMAL_KEEPING_OPS):
            # Precision saturates to 38 whatever the input precisions; the
            # scale is max(ls, rs). Probed: ``*`` does NOT add scales and
            # ``/`` stays Decimal (polars rescales: 1.00 / 3.00 -> 0.33).
            return Decimal(38, max(left.scale, right.scale))
        if isinstance(op, (ast.FloorDiv, ast.Mod)) and polars_profile().decimal_arith_2x:
            return Decimal(38, max(left.scale, right.scale))  # probed 2.1.0
        return _ARITH_INVALID  # // % ** raise InvalidOperationError
    if isinstance(left, Decimal):
        dec, other, dec_is_left = left, right, True
    elif isinstance(right, Decimal):
        dec, other, dec_is_left = right, left, False
    else:  # pragma: no cover — caller guarantees a Decimal operand
        return None
    if isinstance(other, _DECIMAL_FLOAT_PARTNERS):
        # Probed: every float width, either order -> Float64 for all
        # operators except ** (Decimal cannot be a pow base or exponent).
        return _ARITH_INVALID if isinstance(op, ast.Pow) else Float64()
    if type(other) in NUMERIC_DTYPES or isinstance(other, Null):
        # Integer partner (every signed/unsigned width, either order; int
        # literals behave like Int64 columns) and the all-null literal:
        # + - * / widen the precision to 38 and keep the Decimal's scale;
        # // % ** raise InvalidOperationError. A Null operand makes the
        # caller wrap the result in Nullable.
        if isinstance(op, _DECIMAL_KEEPING_OPS):
            return Decimal(38, dec.scale)
        if isinstance(op, (ast.FloorDiv, ast.Mod)) and polars_profile().decimal_arith_2x:
            return Decimal(38, dec.scale)  # probed 2.1.0, both orders
        return _ARITH_INVALID
    if isinstance(other, Boolean):
        # Asymmetric (probed): ``Boolean / Decimal`` -> Float64; every
        # other cell raises (SchemaError "failed to determine supertype",
        # or InvalidOperationError for **).
        if isinstance(op, ast.Div) and not dec_is_left:
            return Float64()
        return _ARITH_INVALID
    if isinstance(other, Utf8):
        # ``+`` stringifies the Decimal and concatenates on polars 1.x; all
        # else errors (polars 2.x rejects ``+`` too — probed 2.1.0).
        if isinstance(op, ast.Add) and not polars_profile().decimal_arith_2x:
            return Utf8()
        return _ARITH_INVALID
    if isinstance(other, (Date, Datetime, Time, Duration, Categorical, Enum, ListT)):
        return _ARITH_INVALID  # probed: all seven operators, both orders
    # Unknown, Struct, Binary, ... — unprobed: silent legacy fallback.
    return None


def _arith_verdict(
    op: ast.operator, left_inner: DataType, right_inner: DataType
) -> DataType | object | None:
    """Three-way outcome for binary arithmetic on Nullable-unwrapped bases.

    Returns the result ``DataType`` when polars allows the combination,
    ``_ARITH_INVALID`` when polars provably rejects it, or ``None`` when an
    operand is outside the fully-understood set (silent legacy fallback).
    """
    if isinstance(left_inner, Decimal) or isinstance(right_inner, Decimal):
        return _decimal_arith(op, left_inner, right_inner)
    lcat = _arith_category(left_inner)
    rcat = _arith_category(right_inner)
    if lcat is None or rcat is None:
        return None
    if lcat in ("num", "bool") and rcat in ("num", "bool"):
        return _numeric_arith(op, left_inner, lcat, right_inner, rcat)
    if "str" in (lcat, rcat):
        # Concat: ``+`` over str/str or str/bool (Boolean casts to its
        # string repr). Every other op or partner dtype errors at runtime.
        if isinstance(op, ast.Add) and {lcat, rcat} <= {"str", "bool"}:
            return Utf8()
        return _ARITH_INVALID
    return _temporal_arith(op, left_inner, lcat, right_inner, rcat)


# ---- comparison / is_in dtype rules (issue #33) ------------------------------
#
# Classification of ``left <cmp> right`` and ``recv.is_in(elements)`` over the
# dtypes whose comparability we fully understand: numeric ∪ {Utf8, Boolean,
# Date, Datetime, Time, Duration, Categorical, Enum}. Verified against polars
# 1.41.2 by driving the full dtype x dtype product through ``df.select``
# (tables in TestComparisonIncompatibleDtypes / TestIsInIncompatibleDtypes).
# Anything outside this set stays silent — false positives are worse than
# false negatives here.

_CMP_OP_SYMBOLS: dict[type[ast.cmpop], str] = {
    ast.Eq: "==",
    ast.NotEq: "!=",
    ast.Lt: "<",
    ast.LtE: "<=",
    ast.Gt: ">",
    ast.GtE: ">=",
}


def _cmp_category(dtype: DataType) -> str | None:
    """``_arith_category`` extended with Categorical / Enum.

    ``None`` means the dtype is outside the fully-understood set (Unknown,
    Null, Decimal, List, ...) and the caller must stay silent.
    """
    cat = _arith_category(dtype)
    if cat is not None:
        return cat
    if isinstance(dtype, Categorical):
        return "cat"
    if isinstance(dtype, Enum):
        return "enum"
    return None


# Unordered category pairs where every comparison operator errors at runtime
# in BOTH operand orders (all six operators share one validity table). The
# asymmetric str/time quirk (``s == t`` ok, ``t == s`` errors) is deliberately
# absent — asymmetric cells stay silent.
_CMP_INVALID_PAIRS: frozenset[frozenset[str]] = frozenset(
    frozenset(pair)
    for pair in (
        ("str", "num"),
        ("str", "date"),
        ("str", "datetime"),
        ("str", "dur"),
        ("bool", "date"),
        ("bool", "datetime"),
        ("bool", "time"),
        ("bool", "dur"),
        ("bool", "cat"),
        ("bool", "enum"),
        ("date", "time"),
        ("date", "dur"),
        ("datetime", "time"),
        ("datetime", "dur"),
        ("time", "dur"),
        ("cat", "num"),
        ("cat", "date"),
        ("cat", "datetime"),
        ("cat", "time"),
        ("cat", "dur"),
        ("cat", "enum"),
        ("enum", "num"),
        ("enum", "date"),
        ("enum", "datetime"),
        ("enum", "time"),
        ("enum", "dur"),
    )
)


def _comparison_invalid(left_inner: DataType, right_inner: DataType) -> bool:
    """True when polars provably rejects comparing the (unwrapped) dtype pair."""
    # Datetime pairs must agree on tz (probed: every comparison operator
    # raises SchemaError for aware vs naive AND for two different zones —
    # polars does not compare instants across zones; issue #50). Date vs
    # tz-aware Datetime stays valid, and ``is_in`` across zones is
    # probed-OK, so this rule lives here and not in the category table.
    if (
        isinstance(left_inner, Datetime)
        and isinstance(right_inner, Datetime)
        and left_inner.tz != right_inner.tz
    ):
        return True
    lcat = _cmp_category(left_inner)
    rcat = _cmp_category(right_inner)
    if lcat is None or rcat is None:
        return False
    return frozenset((lcat, rcat)) in _CMP_INVALID_PAIRS


# ``is_in`` is stricter than comparison: the receiver and element categories
# must match exactly, except int/float interchange and the string-likes
# (str accepts cat and enum partners — but cat x enum errors). Enum x str
# failures are value-dependent (out-of-category values), hence valid here.
_IS_IN_VALID_PAIRS: frozenset[frozenset[str]] = frozenset(
    frozenset(pair)
    for pair in (
        ("num", "num"),
        ("str", "str"),
        ("str", "cat"),
        ("str", "enum"),
        ("cat", "cat"),
        ("enum", "enum"),
        ("bool", "bool"),
        ("date", "date"),
        ("datetime", "datetime"),
        ("time", "time"),
        ("dur", "dur"),
    )
)


def _is_in_numeric_kind(dtype: DataType) -> str | None:
    """int / float / decimal split of the numeric dtypes for 2.x ``is_in``."""
    if isinstance(dtype, (Float16, Float32, Float64)):
        return "float"
    if type(dtype) in NUMERIC_DTYPES:
        return "int"
    if isinstance(dtype, Decimal):
        return "decimal"
    return None


def _is_in_invalid(receiver_inner: DataType, element_inner: DataType) -> bool:
    """True when polars provably rejects ``receiver.is_in([element, ...])``.

    Both dtypes must be inside the fully-understood set; the full category
    product was probed, so any non-valid pair within the set is an error.

    polars 2.x made the coercion strict (probed 2.1.0): integers and floats no
    longer mix, Decimal pairs with integers (which 1.x rejected) but not with
    floats, and a naive Datetime never matches a tz-aware one.
    """
    if polars_profile().strict_is_in:
        rkind = _is_in_numeric_kind(receiver_inner)
        ekind = _is_in_numeric_kind(element_inner)
        if rkind is not None and ekind is not None:
            return rkind != ekind and {rkind, ekind} != {"int", "decimal"}
        if (
            isinstance(receiver_inner, Datetime)
            and isinstance(element_inner, Datetime)
            and (receiver_inner.tz is None) != (element_inner.tz is None)
        ):
            return True
    rcat = _cmp_category(receiver_inner)
    ecat = _cmp_category(element_inner)
    if rcat is None or ecat is None:
        return False
    return frozenset((rcat, ecat)) not in _IS_IN_VALID_PAIRS


# ---- cast structural rules (issue #34) ---------------------------------------
#
# Casts whose source -> target dtype pair polars rejects with BOTH
# ``strict=True`` and ``strict=False`` (``InvalidOperationError`` /
# ``ComputeError`` — structural, not value-dependent). Verified against
# polars 1.41.2 by driving the full source x target product through
# ``df.select`` in both modes (table in TestCastImpossibleDtypes).
# Value-dependent failures (``Utf8 -> Int64``, ``num -> Categorical``,
# ``str/int -> Enum``, ``str -> Struct``) and anything outside the
# understood set stay silent.


def _cast_category(dtype: DataType) -> str | None:
    """Category of a (Nullable-unwrapped) dtype for cast classification.

    Unlike ``_cmp_category`` this splits int/float (``Categorical -> int``
    is allowed via the physical repr while ``Categorical -> float`` is
    rejected) and adds Decimal / List / Struct.
    """
    if isinstance(dtype, (Float16, Float32, Float64)):
        return "float"
    if type(dtype) in NUMERIC_DTYPES:
        return "int"
    if isinstance(dtype, Decimal):
        return "decimal"
    if isinstance(dtype, Utf8):
        return "str"
    if isinstance(dtype, Boolean):
        return "bool"
    if isinstance(dtype, Date):
        return "date"
    if isinstance(dtype, Datetime):
        return "datetime"
    if isinstance(dtype, Time):
        return "time"
    if isinstance(dtype, Duration):
        return "dur"
    if isinstance(dtype, Categorical):
        return "cat"
    if isinstance(dtype, Enum):
        return "enum"
    if isinstance(dtype, ListT):
        return "list"
    if isinstance(dtype, Array):
        return "array"
    if isinstance(dtype, Struct):
        return "struct"
    return None


# Directional (source_category, target_category) pairs that fail in both
# strict modes. Struct *sources* mostly never appear: polars casts a
# Struct's fields instead of rejecting (``Struct -> Utf8`` yields String) —
# except Struct -> Array, probed InvalidOperationError. Scalar ->
# List/Struct only fails for temporal/categorical sources (numeric, str
# and bool sources wrap) but EVERY probed scalar -> Array cast fails
# (issue #53: int/float/str/bool/date/datetime/time/dur InvalidOperation-
# Error, cat/enum ComputeError, both modes). Array -> any non-list-like
# target is "cannot cast Array type" in both modes; Array -> List is
# probed-OK for every probed element pair and ``list -> array`` is
# value-dependent (width) — both handled in ``_cast_invalid``.
_CAST_INVALID_PAIRS: frozenset[tuple[str, str]] = frozenset(
    {("str", "bool"), ("bool", "cat"), ("bool", "enum")}
    | {("date", t) for t in ("bool", "time", "dur", "cat", "enum", "list", "struct")}
    | {("datetime", t) for t in ("bool", "dur", "cat", "enum", "list", "struct")}
    | {("time", t) for t in ("bool", "date", "datetime", "cat", "enum", "list", "struct")}
    | {
        ("dur", t)
        for t in ("str", "bool", "date", "datetime", "time", "cat", "enum", "list", "struct")
    }
    | {
        (s, t)
        for s in ("cat", "enum")
        for t in ("float", "bool", "date", "datetime", "time", "dur", "list", "struct")
    }
    | {
        ("list", t)
        for t in (
            "int",
            "float",
            "str",
            "bool",
            "date",
            "datetime",
            "time",
            "dur",
            "cat",
            "enum",
            "struct",
        )
    }
    | {
        ("array", t)
        for t in (
            "int",
            "float",
            "str",
            "bool",
            "date",
            "datetime",
            "time",
            "dur",
            "cat",
            "enum",
            "struct",
        )
    }
    | {
        (s, "array")
        for s in (
            "int",
            "float",
            "str",
            "bool",
            "date",
            "datetime",
            "time",
            "dur",
            "cat",
            "enum",
            "struct",
        )
    }
)


# Directional (source_category, target_category) pairs whose cast is
# probed VALUE-INDEPENDENT: it succeeds for every value of the source
# dtype, so pandera ``Config.coerce`` can never fail on it (issue #58).
# Probed against pandera coerce + polars strict cast (1.41.2) with
# adversarial values (extreme ints/dates, NaN/inf, non-ASCII, invalid
# UTF-8 bytes):
#
# - formatting into String — but NOT ``dur -> str`` (probed
#   InvalidOperationError, see _CAST_INVALID_PAIRS) and NOT
#   ``Binary -> str`` (depends on the bytes being valid UTF-8);
# - bool <-> numeric (0/1 out, "!= 0" in — NaN/inf included);
# - date -> datetime (midnight), datetime -> date (truncation),
#   datetime -> time (extraction), time -> dur (since midnight);
# - any string is a valid Categorical category; Enum categories are
#   strings;
# - datetime -> datetime and duration -> duration changes are handled
#   structurally in ``_cast_verdict`` (issues #50/#66): tz changes and
#   unit coarsening are value-independent; unit refining is not.
#
# Deliberately absent: numeric -> numeric (narrowing overflows are
# value-dependent — pandera coerce of Float64(-1e308) into Float32 is a
# probed SchemaError; the blanket numeric tolerance lives in
# ``checker._is_coercible_difference`` as legacy policy), Enum targets
# (category membership), Decimal targets (precision overflow), and every
# unprobed cell.
_CAST_ALWAYS_PAIRS: frozenset[tuple[str, str]] = frozenset(
    {
        (s, "str")
        for s in ("int", "float", "bool", "date", "datetime", "time", "cat", "enum", "decimal")
    }
    | {("bool", "int"), ("bool", "float"), ("int", "bool"), ("float", "bool")}
    | {("date", "datetime"), ("datetime", "date"), ("datetime", "time"), ("time", "dur")}
    | {("str", "cat"), ("enum", "cat")}
)


# Three-way cast classification (issues #34 / #58):
# - "never":  polars provably rejects the cast even with ``strict=False``
#             (structural — the pple-invalid-cast trigger);
# - "always": the cast is probed value-independent (the coerce-tolerance
#             trigger);
# - "value-dependent": everything in between, plus every cell outside the
#             probed category set — neither flagged nor tolerated.
CastVerdict = Literal["always", "value-dependent", "never"]


# Casts polars 2.x additionally rejects in both strict modes (probed 2.1.0):
# numeric -> Categorical / Enum, Categorical / Enum -> integer, any flat
# scalar -> List, and String -> Date / Datetime / Time (use ``str.to_*``).
_CAST_INVALID_PAIRS_2X: frozenset[tuple[str, str]] = _CAST_INVALID_PAIRS | frozenset(
    {(s, t) for s in ("int", "float") for t in ("cat", "enum")}
    | {(s, "int") for s in ("cat", "enum")}
    | {(s, "list") for s in ("int", "float", "str", "bool")}
    | {("str", t) for t in ("date", "datetime", "time")}
)


def _cast_verdict(source_inner: DataType, target_inner: DataType) -> CastVerdict:
    """Classify ``source.cast(target)`` — see ``CastVerdict``.

    Equal dtypes are trivially "always" (Unknown excluded: claiming
    anything about it would break gradual typing). ``list -> list`` and
    ``array -> array`` recurse on the element dtypes — a "never" element
    pair makes the container cast "never" (``List(Date) ->
    List(Duration)`` fails in both strict modes), an "always" element pair
    makes ``list -> list`` "always" (probed: pandera coerce casts
    elements), but ``array -> array`` stays "value-dependent" (the widths
    are not modeled). ``array -> list`` is probed-OK for every probed
    element pair and ``list -> array`` only fails when the list lengths
    don't match the width — both value-dependent territory here; the
    issue-#53 coerce leniency for Array-sided pairs is policy in
    ``checker._is_coercible_difference``, not a verdict.
    """
    if isinstance(source_inner, Unknown) or isinstance(target_inner, Unknown):
        return "value-dependent"
    if source_inner == target_inner:
        return "always"
    scat = _cast_category(source_inner)
    tcat = _cast_category(target_inner)
    if scat is None or tcat is None:
        return "value-dependent"
    if (scat == "list" and tcat == "list") or (scat == "array" and tcat == "array"):
        assert isinstance(source_inner, (ListT, Array)) and isinstance(target_inner, (ListT, Array))
        if (
            isinstance(source_inner, Array)
            and isinstance(target_inner, Array)
            and source_inner.width is not None
            and target_inner.width is not None
            and source_inner.width != target_inner.width
        ):
            # Probed (polars 1.41.2, backlog C-7): "cannot cast Array to a
            # different width" raises in both strict modes.
            return "never"
        source_elem = source_inner.inner
        target_elem = target_inner.inner
        if isinstance(source_elem, Nullable):
            source_elem = source_elem.inner
        if isinstance(target_elem, Nullable):
            target_elem = target_elem.inner
        elem_verdict = _cast_verdict(source_elem, target_elem)
        if elem_verdict == "never":
            return "never"
        if elem_verdict == "always" and scat == "list":
            return "always"
        return "value-dependent"
    if {scat, tcat} == {"list", "array"}:
        return "value-dependent"
    if isinstance(source_inner, Datetime) and isinstance(target_inner, Datetime):
        # tz changes are probed value-independent (issue #50). Unit changes
        # (issue #66) are value-independent only toward a coarser-or-equal
        # unit (a division); refining multiplies and overflows for extreme
        # values (probed: Datetime[us] year 9999 -> ns raises
        # InvalidOperationError strict / nulls non-strict).
        if time_unit_refines(source_inner.unit, target_inner.unit):
            return "value-dependent"
        return "always"
    if isinstance(source_inner, Duration) and isinstance(target_inner, Duration):
        # Same unit rule as Datetime (probed: extreme Duration[ms] -> ns
        # raises InvalidOperationError; coarsening always succeeds).
        if time_unit_refines(source_inner.unit, target_inner.unit):
            return "value-dependent"
        return "always"
    invalid_pairs = (
        _CAST_INVALID_PAIRS_2X if polars_profile().strict_casts_2x else _CAST_INVALID_PAIRS
    )
    if (scat, tcat) in invalid_pairs:
        return "never"
    if (scat, tcat) in _CAST_ALWAYS_PAIRS:
        return "always"
    return "value-dependent"


def _cast_invalid(source_inner: DataType, target_inner: DataType) -> bool:
    """True when polars provably rejects the cast even with ``strict=False``."""
    return _cast_verdict(source_inner, target_inner) == "never"


def _has_strict_false_kw(node: ast.Call) -> bool:
    """True if the call passes an explicit literal ``strict=False``.

    ``strict`` is a keyword-only flag on several polars calls with opposite
    consequences: on ``Expr.cast`` / ``DataFrame.cast`` / ``str.to_integer`` /
    ``str.to_datetime`` it injects nulls (issues #125/#129), while on
    ``DataFrame.drop`` it makes a missing column a legal no-op (issue #132).
    """
    for kw in node.keywords:
        if kw.arg == "strict" and isinstance(kw.value, ast.Constant) and kw.value.value is False:
            return True
    return False


def _tz_injects_null(node: ast.Call) -> bool:
    """True if ``dt.replace_time_zone`` passes a literal ``ambiguous="null"`` or
    ``non_existent="null"`` (issue #152).

    Those DST policies map ambiguous (fall-back, occurs twice) and non-existent
    (spring-forward gap) local times to null — value-dependent injection, like
    ``strict=False``. The other policy values (``"raise"`` / ``"earliest"`` /
    ``"latest"``) keep the result non-null.
    """
    for kw in node.keywords:
        if (
            kw.arg in ("ambiguous", "non_existent")
            and isinstance(kw.value, ast.Constant)
            and kw.value.value == "null"
        ):
            return True
    return False


# (signed?, bit-width) for every integer dtype — drives the strict=False
# null-injection check (issue #125). An integer cast target holds the source's
# full value domain (so strict=False adds no nulls) iff it is at least as wide
# with a compatible sign; otherwise overflow / a negative-into-unsigned value
# is mapped to null.
_INT_SIGN_WIDTH: dict[type[DataType], tuple[bool, int]] = {
    Int8: (True, 8),
    Int16: (True, 16),
    Int32: (True, 32),
    Int64: (True, 64),
    Int128: (True, 128),
    UInt8: (False, 8),
    UInt16: (False, 16),
    UInt32: (False, 32),
    UInt64: (False, 64),
    UInt128: (False, 128),
}


def _int_target_holds_source(source_inner: DataType, target_inner: DataType) -> bool:
    """True if every value of integer ``source`` fits in integer ``target``."""
    s = _INT_SIGN_WIDTH.get(type(source_inner))
    t = _INT_SIGN_WIDTH.get(type(target_inner))
    if s is None or t is None:
        return True  # unknown width — assume safe (never over-nullify)
    s_signed, s_width = s
    t_signed, t_width = t
    if s_signed == t_signed:
        return t_width >= s_width
    if not s_signed and t_signed:
        # unsigned -> signed needs a strictly wider signed type (UInt8's 255
        # does not fit in Int8, but fits in Int16).
        return t_width > s_width
    # signed -> unsigned: negative values never fit.
    return False


def _cast_injects_nulls(source_inner: DataType, target_inner: DataType) -> bool:
    """Whether ``source.cast(target, strict=False)`` can turn an in-domain
    source value into null — i.e. ``strict=True`` would raise (issue #125).

    Probed polars 1.41.2. Returns True ONLY for provably-fallible casts
    (default False), so a non-strict cast is over-nullified only when null
    injection is certain — widening / lossless casts (int->float, narrow->wide
    int, float->float, bool->numeric, ->Utf8) keep the receiver's nullability.
    """
    # Utf8 source: an unparseable string becomes null when parsed to a numeric
    # or temporal target (str->str / ->Categorical / ->Enum never fail).
    if isinstance(source_inner, Utf8):
        return type(target_inner) in NUMERIC_DTYPES or isinstance(
            target_inner, (Date, Datetime, Time, Duration)
        )
    tgt_is_int = type(target_inner) in INTEGER_DTYPES
    # Float -> integer: NaN / inf / out-of-range values become null.
    if type(source_inner) in FLOAT_DTYPES and tgt_is_int:
        return True
    # Integer -> integer: overflow / sign mismatch becomes null.
    if type(source_inner) in INTEGER_DTYPES and tgt_is_int:
        return not _int_target_holds_source(source_inner, target_inner)
    return False


def _cast_nonstrict_nullable(source_inner: DataType, target: DataType) -> DataType | None:
    """``Nullable(target)`` when a ``strict=False`` cast provably injects nulls
    (issue #125); ``None`` otherwise (the caller keeps the receiver's own
    nullability — a lossless cast adds nothing)."""
    target_inner = target.inner if isinstance(target, Nullable) else target
    if not _cast_injects_nulls(source_inner, target_inner):
        return None
    return Nullable(target_inner)


# Inverse of _INT_SIGN_WIDTH, for fitting integer literals (issue #147).
_INT_BY_SIGN_WIDTH: dict[tuple[bool, int], type[DataType]] = {
    sw: cls for cls, sw in _INT_SIGN_WIDTH.items()
}


def _minimal_int_dtype(col_inner: DataType, value: int) -> DataType | None:
    """Smallest same-sign integer dtype (at least as wide as ``col_inner``) that
    holds ``value`` — the literal-fitting rule (issue #147). ``None`` when the
    value fits no modeled width of that sign (e.g. a negative into an unsigned
    column)."""
    sw = _INT_SIGN_WIDTH.get(type(col_inner))
    if sw is None:
        return None
    signed, col_width = sw
    for width in sorted({w for (s, w) in _INT_BY_SIGN_WIDTH if s == signed}):
        if width < col_width:
            continue
        if signed:
            if -(1 << (width - 1)) <= value <= (1 << (width - 1)) - 1:
                return _INT_BY_SIGN_WIDTH[(True, width)]()
        elif 0 <= value <= (1 << width) - 1:
            return _INT_BY_SIGN_WIDTH[(False, width)]()
    return None


def _signed_safe_dtype(col_inner: DataType) -> DataType | None:
    """Smallest SIGNED integer that safely holds an UNSIGNED column's full range
    (issue #149).

    A negative literal can never fit an unsigned column, so polars resolves the
    operation to a signed supertype of double the column width, capped at Int64
    (``u8 -> Int16``, ``u16 -> Int32``, ``u32 -> Int64``, ``u64 -> Int64``).
    ``None`` for a dtype that is not a modeled unsigned integer.
    """
    sw = _INT_SIGN_WIDTH.get(type(col_inner))
    if sw is None or sw[0]:  # not modeled, or already signed
        return None
    return _INT_BY_SIGN_WIDTH[(True, min(sw[1] * 2, 64))]()


def _fit_literal_operands(
    col_inner: DataType, lit_inner: DataType, lit_value: int | float
) -> tuple[DataType, DataType]:
    """Adjust ``(column, literal)`` operand dtypes so the promotion lattice
    reproduces polars' literal-fitting result (issues #147, #149).

    A float column absorbs any literal into its own width. An integer column
    adopts its dtype for an int literal that fits (else the minimal same-sign
    widening). A NEGATIVE int literal against an unsigned column can never fit;
    polars resolves it to a signed supertype, so promote the column to its
    signed-safe width and fit the literal to its minimal signed width — the
    lattice then yields the right signed result, incl. ``UInt64 -> Int64`` which
    the raw column-vs-column supertype (Float64) would miss. An integer column
    with a FLOAT literal keeps both dtypes so the supertype widens to Float64.
    Returns the operands unchanged when nothing fits.
    """
    if type(col_inner) in FLOAT_DTYPES:
        return col_inner, col_inner
    if type(col_inner) in INTEGER_DTYPES and isinstance(lit_value, int):
        fitted = _minimal_int_dtype(col_inner, lit_value)
        if fitted is not None:
            return col_inner, fitted
        signed_col = _signed_safe_dtype(col_inner)
        if signed_col is not None:
            return signed_col, _minimal_int_dtype(Int8(), lit_value) or Int64()
    return col_inner, lit_inner


def _fold_numeric_constant(node: ast.expr) -> int | float | None:
    """Value of a bare int/float literal, folding a leading unary ``+``/``-``
    sign (issue #149).

    ``-1`` parses as ``UnaryOp(USub, Constant(1))`` — not a bare ``ast.Constant``
    — so without this fold a negative literal escapes the fit path entirely.
    Bools are excluded; other expressions return ``None``.
    """
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.USub, ast.UAdd)):
        inner = _fold_numeric_constant(node.operand)
        if inner is None:
            return None
        return -inner if isinstance(node.op, ast.USub) else inner
    if (
        isinstance(node, ast.Constant)
        and isinstance(node.value, (int, float))
        and not isinstance(node.value, bool)
    ):
        return node.value
    return None


def _arith_literal_value(node: ast.expr) -> int | float | None:
    """The numeric value of a bare int/float literal operand (issues #147, #149).

    Recognises a bare ``ast.Constant`` (int/float, not bool, possibly with a
    unary sign) and ``pl.lit(<int/float const>)`` without an explicit ``dtype=``
    (a pinned dtype is not fitted). Columns, expressions and dtyped literals
    return ``None``.
    """
    value = _fold_numeric_constant(node)
    if value is not None:
        return value
    if (
        isinstance(node, ast.Call)
        and isinstance(node.func, ast.Attribute)
        and node.func.attr == "lit"
        and isinstance(node.func.value, ast.Name)
        and node.func.value.id == "pl"
        and not any(kw.arg == "dtype" for kw in node.keywords)
        and node.args
    ):
        return _fold_numeric_constant(node.args[0])
    return None


def _literal_fill_result(col_inner: DataType, fill_node: ast.expr) -> DataType | None:
    """Result dtype of a numeric column combined with a scalar literal fill —
    ``fill_null(value)`` / ``shift(fill_value=)`` (issue #156).

    polars fits the literal to the column exactly like a binary operand
    (#147/#149): it adopts the column dtype when it fits, else the minimal
    widening (``i8`` filled with ``1000`` -> Int16), folds a unary sign
    (``-1`` fits), and resolves a negative literal against an unsigned column to
    the signed supertype. ``None`` when the fill is not a bare numeric literal
    or the column is not numeric — the caller keeps its existing handling
    (bool / str / expression fills, and the strategy path).
    """
    value = _arith_literal_value(fill_node)
    if value is None:
        return None
    if type(col_inner) not in INTEGER_DTYPES and type(col_inner) not in FLOAT_DTYPES:
        return None
    lit_inner: DataType = Int64() if isinstance(value, int) else Float64()
    col_adj, lit_adj = _fit_literal_operands(col_inner, lit_inner, value)
    merged = supertype(col_adj, lit_adj)
    return merged if merged is not None else col_inner


def _int_value_fits(col_inner: DataType, value: int) -> bool:
    """True if integer ``value`` fits the exact range of integer ``col_inner``
    (issue #156). Drives the ``clip`` bound check: a bound outside the column
    dtype's range is a provable InvalidOperationError (clip never widens, unlike
    fill_null/shift). Reuses ``_minimal_int_dtype``: a value fits iff its minimal
    same-sign dtype is exactly the column's (a wider fit, or ``None`` for a
    negative into an unsigned column, means out of range)."""
    fitted = _minimal_int_dtype(col_inner, value)
    return fitted is not None and type(fitted) is type(col_inner)


# ``Expr.diff`` on an unsigned-int receiver widens to the signed dtype of
# the next width so negative differences are representable (probed polars
# 1.41.2; issue #46). UInt128 is absent: it has no wider signed dtype and
# polars keeps UInt128.
_DIFF_UNSIGNED_WIDENING: dict[type[DataType], DataType] = {
    UInt8: Int16(),
    UInt16: Int32(),
    UInt32: Int64(),
    UInt64: Int64(),
}


def _wrap_like(receiver: DataType, new_inner: DataType) -> DataType:
    """Preserve the receiver's outer ``Nullable`` wrapper around a new inner dtype."""
    if isinstance(receiver, Nullable):
        return Nullable(new_inner)
    return new_inner


def _lazy_like(result: FrameType | None, source: FrameType | None) -> FrameType | None:
    """Stamp ``source.is_lazy`` onto a freshly-built ``result`` FrameType.

    ``ops/{join,groupby,reshape}.py`` build new FrameTypes without knowing
    about laziness — the analyser post-processes their output through this
    helper so the eager/lazy distinction is preserved across the operation.

    Also propagates the @rowpoly ``row_var_dropped`` flag (pple-rowpoly-not-preserved): once a
    predicate-keyed reduction may have dropped an unknown caller extra, no
    downstream frame method restores it, so the diagnostic mark is sticky
    across the chain. Only meaningful while the frame stays OPEN — a closed
    result already has an exact pinned set the sentinel probe checks directly.
    """
    if result is None or source is None:
        return result
    result.is_lazy = source.is_lazy
    # A self-reducing op (select / drop) already stamped its own
    # ``row_var_dropped`` / ``row_var_drop_node`` (the latter possibly ``None``
    # when it stacked onto a prior drop — deliberately unattributable). Do NOT
    # overwrite that: only NON-reducing ops (with_columns / rename / cast / sort
    # / filter — which leave ``row_var_dropped`` False) inherit from the source.
    result_self_reduced = result.row_var_dropped
    # Monotonic: once a predicate reduction may have dropped a caller extra,
    # no downstream frame method restores it (add-only / rename / cast / sort /
    # filter all keep the gap), so the mark sticks regardless of open/closed.
    if source.row_var_dropped and not result_self_reduced:
        result.row_var_dropped = True
        # Carry the originating reduction (node, method) forward so a later
        # add-only / rename op (e.g. ``df.select(~D).with_columns(...)``) keeps
        # the @rowpoly ``drops=`` relaxation checkable on the RETURN frame.
        result.row_var_drop_node = source.row_var_drop_node
    return result


def _set_lazy(result: FrameType | None, lazy: bool) -> FrameType | None:
    """Force ``is_lazy`` to a specific value (for ``df.lazy()`` / ``lf.collect()``)."""
    if result is None:
        return None
    result.is_lazy = lazy
    return result


def _missing_column_diag(frame: FrameType, name: str) -> tuple[str, str]:
    """(code, message) for a missing-column reference on a CLOSED frame.

    Checked-island semantics (issue #83): on a frame bound from a
    non-strict declared schema the lookup is an interface violation
    against the declaration (pple-undeclared-column, honest wording — the schema admits
    caller extras at runtime); on an exact frame it is a provable
    runtime miss (pple-column-not-found).
    """
    if frame.nonstrict_schema is not None:
        return UNDECLARED_COLUMN, (
            f"column '{name}' is not declared in schema "
            f"'{frame.nonstrict_schema}' — the (non-strict) schema admits "
            f"extra columns at runtime, but this function's declaration "
            f"does not promise it. Declare the column on the schema, or "
            f"take a bare pl.DataFrame parameter for row-polymorphic helpers"
        )
    return COLUMN_NOT_FOUND, (
        f"Column '{name}' not found{frame.origin_note()}. "
        f"Available columns: {list(frame.columns.keys())}"
    )


def _undeclared_column_fix(
    schema_name: str,
    column: str,
    schema_registry: SchemaRegistry | None,
    suggested_dtype: str | None = None,
) -> dict | None:
    """Build the pple-undeclared-column "declare the column on the schema" quick-fix object
    (Batch B, Request 2), or ``None`` when it can't be built soundly.

    Shape: ``{schema, column, schema_file, schema_insert_line,
    suggested_dtype?}``. ``schema_file`` is the absolute path of the file that
    DEFINES the schema (a different module for an imported schema) — sourced
    from ``Schema.source_file``; the whole object is OMITTED when that is
    unknown (absence = "no quick fix", never a guessed path).
    ``schema_insert_line`` is the 1-indexed line to insert a new field: after
    the last existing field (max ``field_spans`` end_line) or, when the schema
    has no fields, after the class header. ``suggested_dtype`` is included only
    when a statically-known inferred dtype NAME was supplied."""
    if schema_registry is None:
        return None
    schema = schema_registry.get(schema_name)
    if schema is None or schema.source_file is None:
        return None

    insert_line: int | None = None
    for span in schema.field_spans.values():
        end = span.end_line if span.end_line is not None else span.line
        if insert_line is None or end > insert_line:
            insert_line = end
    if insert_line is None:
        # No declared fields — insert right after the class header.
        insert_line = schema.header_line
    if insert_line is None:
        return None
    insert_line += 1

    fix: dict = {
        "schema": schema_name,
        "column": column,
        "schema_file": schema.source_file,
        "schema_insert_line": insert_line,
    }
    if suggested_dtype is not None:
        fix["suggested_dtype"] = suggested_dtype
    return fix


def _relax_param_fields(
    frame: FrameType,
    param_relax_info: dict[str, tuple[str, Span]] | None,
) -> tuple[str | None, dict | None]:
    """``(param_name, param_annotation_range)`` for the pple-undeclared-column "relax the
    param" helper (Batch B, Request 4), or ``(None, None)`` when the frame's
    source parameter can't be cleanly identified.

    The frame's ``schema_name`` keys ``param_relax_info`` — which only holds
    schemas bound to exactly one frame-typed parameter — so an ambiguous
    (duplicate-schema) source param soundly yields nothing."""
    if param_relax_info is None or frame.schema_name is None:
        return None, None
    entry = param_relax_info.get(frame.schema_name)
    if entry is None:
        return None, None
    param_name, span = entry
    return param_name, _span_dict(span)


def _span_dict(span: Span) -> dict:
    """A :class:`Span` as a ``{line, column, end_line?, end_column?}`` dict
    (1-indexed line, 0-indexed col). ``end_line`` / ``end_column`` are
    included only when known."""
    out: dict = {"line": span.line, "column": span.column}
    if span.end_line is not None:
        out["end_line"] = span.end_line
    if span.end_column is not None:
        out["end_column"] = span.end_column
    return out


def _missing_column_tagged(
    frame: FrameType,
    name: str,
    schema_registry: SchemaRegistry | None = None,
    param_relax_info: dict[str, tuple[str, Span]] | None = None,
) -> TaggedError:
    """:func:`_missing_column_diag` as a structured :class:`TaggedError`.

    Same byte-for-byte text as ``tag(*_missing_column_diag(frame, name))``;
    additionally carries the looked-up ``column`` and, for the pple-undeclared-column island
    case, the non-strict ``schema`` name (sourced from ``nonstrict_schema``,
    not parsed from the message), the structured ``fix`` quick-fix object
    (Batch B, Request 2 — only when ``schema_registry`` resolves the defining
    file), and the "relax the param" helper fields (Request 4)."""
    code, msg = _missing_column_diag(frame, name)
    schema = frame.nonstrict_schema if code == UNDECLARED_COLUMN else None
    fix = None
    param_name = None
    param_range = None
    if code == UNDECLARED_COLUMN and schema is not None:
        fix = _undeclared_column_fix(schema, name, schema_registry)
        param_name, param_range = _relax_param_fields(frame, param_relax_info)
    return tagged_error(
        code,
        msg,
        column=name,
        schema=schema,
        fix=fix,
        param_name=param_name,
        param_annotation_range=param_range,
    )


def _column_not_found_tagged(
    e: ColumnNotFoundError,
    schema_registry: SchemaRegistry | None = None,
    param_relax_info: dict[str, tuple[str, Span]] | None = None,
) -> TaggedError:
    """Convert a :class:`ColumnNotFoundError` into a structured
    :class:`TaggedError`, preserving the message text exactly while exposing
    the exception's ``column`` / ``schema`` for JSON consumers.

    For the pple-undeclared-column island case the structured ``fix`` quick-fix object (Batch
    B, Request 2 — only when ``schema_registry`` resolves the defining file)
    and the "relax the param" helper fields (Request 4 — keyed by the
    exception's schema) are attached too."""
    code = getattr(e, "code", COLUMN_NOT_FOUND)
    column = getattr(e, "column", None)
    schema = getattr(e, "schema", None)
    fix = None
    param_name = None
    param_range = None
    if code == UNDECLARED_COLUMN and schema is not None and column is not None:
        fix = _undeclared_column_fix(schema, column, schema_registry)
        if param_relax_info is not None:
            entry = param_relax_info.get(schema)
            if entry is not None:
                param_name, span = entry
                param_range = _span_dict(span)
    return tagged_error(
        code,
        str(e),
        column=column,
        schema=schema,
        fix=fix,
        param_name=param_name,
        param_annotation_range=param_range,
    )


def _call_result_frame(declared: FrameType | None, source_name: str) -> FrameType | None:
    """The FrameType a call site binds for a callee's declared return.

    A ``strict=False`` return schema is pandera's "at least these
    columns": the callee may preserve arbitrary caller columns (the
    row-polymorphic helper pattern) and ``check_types`` passes them
    through — so the call result is an OPEN frame (issue #81). The
    pandera-expressible signature cannot share the row variable between
    parameter and return, so the caller's extra columns degrade to
    Unknown through the call rather than keeping their dtypes.
    ``strict=True`` returns stay closed — that closure is what makes
    select-style proofs possible. Always a fresh FrameType so downstream
    laziness stamping never mutates the registry's cached signature.
    """
    if declared is None:
        return None
    return FrameType(
        columns=dict(declared.columns),
        strict=declared.strict,
        rest=None if declared.strict else RowVar(source_name),
        is_lazy=declared.is_lazy,
        coerce=declared.coerce,
    )


def _thread_row_poly_extras(
    sig: FunctionSignature,
    arg_types: list[FrameType | None],
    base: FrameType,
    only_params: set[str] | None = None,
) -> FrameType:
    """Thread a ``@rowpoly`` helper's caller extras into ``base`` (C-14 Tier 3/5).

    A row-polymorphic helper preserves the caller's columns beyond the
    declared parameter schema. ``base`` is the declared-return frame from
    ``_call_result_frame``; this adds each such extra column WITH ITS REAL
    DTYPE so a downstream read keeps precise typing instead of degrading to
    the open-frame ``Unknown`` (the gap named in ``_call_result_frame``'s
    docstring). Trusts the ``@rowpoly`` contract — Tier 4 verifies the body
    actually preserves the row variable.

    Extras = (argument columns) − (declared parameter columns), unioned over
    every frame parameter position (``@rowpoly("R")``) or only the named
    parameters when ``only_params`` is given (``@rowpoly(a="R1", b="R2")``,
    Tier 5). Declared-return columns win on a name collision (the helper's
    explicit output contract). The same extra name arriving from two arguments
    with differing dtypes unifies, falling back to ``Unknown`` when there is no
    unifier.

    A ``strict`` declared return cannot carry extras: ``@pa.check_types``
    validates the helper's return against the strict schema and rejects any
    caller column beyond it, so threading them would claim columns that fail
    at runtime. Such a return is left untouched (a @rowpoly on a strict-return
    helper is a no-op — the surface is only meaningful with an open return).

    A declared ``@rowpoly("R", drops=<selector>)`` restriction excludes the
    matching caller extras from the threaded set: the helper removes them, so
    claiming them present would be a false negative (a downstream read of a
    dropped column would falsely type-check). Extras the declared selector
    matches over the argument frame are dropped; an unresolvable selector drops
    EVERY extra for that argument (lenient — prefer omitting a column over
    falsely keeping it). The dropped extra simply degrades to the open frame's
    ``Unknown`` / absent, never a precise claim.
    """
    if base.strict:
        return base
    drops_decl = sig.rowpoly_drops
    extras: dict[str, ColumnSpec] = {}
    for idx, arg_type in enumerate(arg_types):
        if arg_type is None:
            continue
        param = sig.get_param_by_position(idx)
        if param is None:
            continue
        param_name, param_type = param
        if only_params is not None and param_name not in only_params:
            continue
        # Columns the declared ``drops=`` selector removes — never thread them.
        # ``None`` (unresolvable over this argument frame) means we cannot prove
        # any extra survives, so drop them all (lenient over a false claim).
        dropped_extras: set[str] | None = None
        if drops_decl is not None:
            matched = _resolve_selector(drops_decl, arg_type)
            dropped_extras = set(matched) if matched is not None else None
        for name, spec in arg_type.columns.items():
            if name in param_type.columns:
                continue
            if drops_decl is not None and (dropped_extras is None or name in dropped_extras):
                continue
            existing = extras.get(name)
            if existing is None:
                extras[name] = spec
            elif existing.dtype != spec.dtype:
                try:
                    unified = unify_types(existing.dtype, spec.dtype)
                except TypeUnificationError:
                    unified = Unknown()
                extras[name] = ColumnSpec(
                    dtype=unified, required=existing.required and spec.required
                )
    # Drop extras the declared return already specifies (its contract wins).
    new_extras = {n: s for n, s in extras.items() if n not in base.columns}
    if not new_extras:
        return base
    result = copy.copy(base)
    result.columns = {**base.columns, **new_extras}
    return result


def _is_cast_func(node: ast.expr) -> bool:
    """Recognise ``cast`` (from ``typing import cast``) and ``typing.cast``.

    Also accepts ``t.cast`` or any ``<alias>.cast`` form — at AST time we
    can't always resolve the import alias, and ``cast`` is unambiguous
    enough as a name that treating it as the typing helper is safe.
    """
    if isinstance(node, ast.Name) and node.id == "cast":
        return True
    return isinstance(node, ast.Attribute) and node.attr == "cast"


def _unwrap_cast(node: ast.expr) -> ast.expr:
    """If ``node`` is ``cast(T, value)`` / ``typing.cast(T, value)``, return
    the inner ``value`` expression — recursively, in case of nested casts.

    ``typing.cast`` is a no-op at runtime; users add it so that mypy/pyright
    see the call's static type as ``T``. polypolarism verifies the user's
    claim by inferring the inner expression and checking it against the
    surrounding context (function return type, narrowed variable, etc.).
    Otherwise the cast would just hide ``Schema.validate(...)`` from us.
    """
    while isinstance(node, ast.Call) and _is_cast_func(node.func) and len(node.args) >= 2:
        node = node.args[1]
    return node


class _ReplaceNode(ast.NodeTransformer):
    """Swap one specific node — matched by identity — for a replacement.

    Used by the plural-``pl.col`` expansion (issue #42): each clone of the
    surrounding expression gets its plural node replaced by a single-name
    ``pl.col(name)``. Identity matching makes the target unambiguous even
    when the tree contains structurally equal calls.
    """

    def __init__(self, target: ast.AST, replacement: ast.AST) -> None:
        self.target = target
        self.replacement = replacement

    def visit(self, node: ast.AST) -> ast.AST:
        if node is self.target:
            return self.replacement
        return self.generic_visit(node)


def _contains_name_accessor(node: ast.expr) -> bool:
    """Whether the expression tree contains a ``.name`` accessor (issue #56).

    Consulted by the select / with_columns layers when a positional
    expression resolved to a dtype but no output name: a ``.name.*`` chain
    with a statically unknowable result name (``map``, a non-literal
    prefix, ...) still produces a column at runtime, so the result frame
    is opened (``rest`` set) instead of losing the column — a missing
    declared column downstream would be a false positive.
    """
    return any(isinstance(sub, ast.Attribute) and sub.attr == "name" for sub in ast.walk(node))


def _is_positional_selector(node: ast.expr) -> bool:
    """Whether ``node`` is a positional column selector (issue #142).

    ``pl.nth(i)`` / ``pl.first()`` / ``pl.last()`` select a column BY POSITION —
    the output name isn't inferable when the column order isn't pinned, so the
    select opens the result frame (a loud degrade) instead of hard-failing.
    ``pl.first("col")`` / ``pl.last("col")`` (with an argument) are value
    aggregations, not selectors.
    """
    if not (
        isinstance(node, ast.Call)
        and isinstance(node.func, ast.Attribute)
        and isinstance(node.func.value, ast.Name)
        and node.func.value.id == "pl"
    ):
        return False
    if node.func.attr == "nth":
        return True
    return node.func.attr in ("first", "last") and not node.args


def _nonboolean_predicate_error(
    dtype: DataType | None, op: str = "filter", noun: str = "predicate"
) -> str | None:
    """Return a pple-non-boolean-predicate message when a filter predicate's / when-condition's
    dtype is known and not Boolean (issues #28 / #37).

    ``None`` (unresolved) and ``Unknown`` dtypes are never flagged — we don't
    guess. A ``Nullable`` wrapper is unwrapped first: ``Nullable[Boolean]``
    is a valid predicate (null rows are simply dropped by ``filter``; a null
    ``when`` condition takes the otherwise branch — both probed).
    """
    if dtype is None:
        return None
    inner = dtype.inner if isinstance(dtype, Nullable) else dtype
    if isinstance(inner, (Boolean, Unknown)):
        return None
    return tag(
        NON_BOOLEAN_PREDICATE,
        f"{op}: {noun} has dtype {dtype}, expected Boolean — "
        f"polars only accepts boolean {noun}s "
        f"(use a comparison or `.is_*()` method)",
    )


# ---- namespace accessor receiver dtypes (issue #31) -------------------------
#
# Which (Nullable-unwrapped) receiver dtypes each expression sub-namespace
# accepts. Verified against polars 1.41.2:
# - ``.str`` rejects every non-String dtype at runtime, Categorical/Enum
#   included ("InvalidOperationError: expected String type, got: cat"), so
#   only Utf8 passes.
# - ``.list`` requires List and ``.arr`` requires Array (issue #53) —
#   probed: every ``.arr.*`` method on a List column raises
#   "InvalidOperationError: expected Array datatype for array operation"
#   and ``.list.*`` on an Array column raises "expected List data type".
# - ``.bin`` rejects every non-Binary dtype (issue #51) — probed: Int64
#   and String receivers both raise "SchemaError: expected `Binary`".
# - ``.cat`` requires Categorical or Enum (issue #54) — probed: Int64,
#   String, Date, Boolean and List receivers all raise "SchemaError:
#   expected an Enum or Categorical type".
# Unknown / unresolved receivers are exempted by the caller.
_NAMESPACE_VALID_DTYPES: dict[str, tuple[type[DataType], ...]] = {
    "str": (Utf8,),
    "dt": (Date, Datetime, Time, Duration),
    "list": (ListT,),
    "arr": (Array,),
    "struct": (Struct,),
    "bin": (Binary,),
    "cat": (Categorical, Enum),
}

_NAMESPACE_EXPECTED_DESC: dict[str, str] = {
    "str": "a String column",
    "dt": "a temporal column (Date, Datetime, Time or Duration)",
    "list": "a List column",
    "arr": "an Array column",
    "struct": "a Struct column",
    "bin": "a Binary column",
    "cat": "a Categorical or Enum column",
}

# Exception polars raises for a wrong receiver dtype — named in the pple-wrong-namespace-dtype
# message. Every namespace raises InvalidOperationError except ``.cat``
# (probed: SchemaError "expected an Enum or Categorical type").
_NAMESPACE_RUNTIME_ERROR: dict[str, str] = {
    "cat": "SchemaError",
}


def _str_constant(node: ast.expr) -> str | None:
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        return node.value
    return None


def _call_arg(call: ast.Call | None, *, position: int, name: str) -> ast.expr | None:
    """One call argument: positional index or keyword (keyword wins)."""
    if call is None:
        return None
    node: ast.expr | None = None
    if position < len(call.args):
        node = call.args[position]
    for kw in call.keywords:
        if kw.arg == name:
            node = kw.value
    return node


def _int_literal(node: ast.expr | None) -> int | None:
    """The value of an explicit int literal (bools excluded), else None."""
    if isinstance(node, ast.Constant) and type(node.value) is int:
        return node.value
    return None


def _stdvar_ddof_zero(call: ast.Call) -> bool:
    """True when a ``std``/``var`` call carries an explicit literal ``ddof=0``.

    ``Expr.std(ddof: int = 1)`` / ``Expr.var(ddof: int = 1)`` take ``ddof``
    as the first positional parameter (probed, polars 1.41.2). ``ddof=0``
    is total on non-empty input (a singleton group yields 0.0, not null);
    anything else — including a non-literal value — stays conservative.
    """
    return _int_literal(_call_arg(call, position=0, name="ddof")) == 0


def _udf_list_wraps_in_agg(node: ast.expr) -> bool:
    """True when an ``agg(...)`` entry's terminal call is a UDF whose result
    polars implicitly list-aggregates in grouped context (issue #86).

    Probed on polars 1.41.2 and 1.37.0 (identical):

    - ``Expr.map_elements(...)`` -> ``List(return_dtype)`` regardless of
      ``returns_scalar=`` (deprecated since polars 1.32.0 and ignored:
      ``returns_scalar=True`` still yields the List);
    - ``Expr.map_batches(...)`` / ``pl.map_groups(...)`` ->
      ``List(return_dtype)`` unless ``returns_scalar=True`` (then the
      scalar ``return_dtype`` — the custom-aggregation-function pattern).

    A native aggregation chained after the UDF (``.map_elements(...).sum()``)
    reduces as usual and never reaches this check — the UDF is then not the
    terminal call. Elementwise contexts (``select``/``with_columns``) never
    consult this; they keep the scalar dtype. A non-literal
    ``returns_scalar=`` value stays conservative on the default (wrap).
    """
    if not isinstance(node, ast.Call) or not isinstance(node.func, ast.Attribute):
        return False
    method = node.func.attr
    if method == "map_elements":
        return True
    if method == "map_batches" or (
        method == "map_groups"
        and isinstance(node.func.value, ast.Name)
        and node.func.value.id == "pl"
    ):
        return not any(
            kw.arg == "returns_scalar"
            and isinstance(kw.value, ast.Constant)
            and kw.value.value is True
            for kw in node.keywords
        )
    return False


# Expression methods that reduce a group to one value inside ``agg`` (issue
# #168). Probed by calling every zero-arg ``Expr`` method in
# ``group_by().agg()`` on polars 1.41.2 and 2.2.0 (``is_sorted`` is 2.x-only),
# plus the arg-taking reducers (``quantile``, ``get(<int>)``, ``max_by`` ...).
_AGG_REDUCING_METHODS: frozenset[str] = frozenset(
    {
        "all",
        "any",
        "approx_n_unique",
        "approx_quantile",
        "arg_max",
        "arg_min",
        "bitwise_and",
        "bitwise_or",
        "bitwise_xor",
        "count",
        "dot",
        "entropy",
        "first",
        "has_nulls",
        "implode",
        "index_of",
        "is_empty",
        "is_sorted",
        "item",
        "kurtosis",
        "last",
        "len",
        "lower_bound",
        "max",
        "max_by",
        "mean",
        "median",
        "min",
        "min_by",
        "n_unique",
        "nan_max",
        "nan_min",
        "null_count",
        "product",
        "quantile",
        "skew",
        "std",
        "sum",
        "upper_bound",
        "var",
    }
)

# Methods that turn an already-reduced (scalar) value back into a per-group
# column, so ``agg`` list-wraps them (probed 1.41.2 / 2.2.0:
# ``pl.col("x").sum().head(1)`` -> ``List(Int64)``). Other methods on a
# scalar keep it scalar (``sum().abs()`` / ``.sort()`` / ``.cum_sum()``).
_AGG_SCALAR_TO_COLUMN_METHODS: frozenset[str] = frozenset(
    {"drop_nulls", "explode", "head", "over", "repeat_by", "unique"}
)

# Expression methods whose arguments are combined elementwise with the
# receiver (``a.add(b)``): a column argument makes the result a column.
_AGG_BINARY_METHODS: frozenset[str] = frozenset(
    {
        "add",
        "and_",
        "eq",
        "eq_missing",
        "floordiv",
        "ge",
        "gt",
        "le",
        "lt",
        "mod",
        "mul",
        "ne",
        "ne_missing",
        "or_",
        "pow",
        "sub",
        "truediv",
        "xor",
    }
)

_EXPR_NAMESPACES: frozenset[str] = frozenset(
    {"str", "dt", "list", "arr", "struct", "bin", "cat", "name", "meta"}
)


def _agg_yields_column(node: ast.expr, *, str_is_col: bool = True) -> bool:
    """True when an ``agg(...)`` entry provably yields one value PER ROW of
    the group, so polars implicitly list-aggregates it (issues #27/#86/#168).

    ``False`` means "reduces to a scalar per group" OR "unknown" — both keep
    the pre-#168 element dtype, so an unrecognised shape never gains a
    spurious ``List`` wrap. Rules (probed, polars 1.41.2 and 2.2.0):

    - ``pl.col(...)`` / a bare column-name string is a column; literals,
      ``pl.lit`` and ``pl.<agg>(...)`` shorthands are scalars;
    - a reducing method (``_AGG_REDUCING_METHODS``, ``str.join``) is a
      scalar whatever its receiver; ``_AGG_SCALAR_TO_COLUMN_METHODS`` are a
      column whatever theirs; every other method / namespace method follows
      its receiver;
    - arithmetic / comparison / ``when-then-otherwise`` / horizontal
      ``pl.<fn>(...)`` are a column when ANY operand is one (scalars
      broadcast: ``pl.col("x").first() + pl.col("x")`` is a List).

    ``str_is_col``: a bare string is a column name at the top level and in
    ``pl.<fn>`` / ``when`` args, but a literal as a binary operand
    (polars parses those with ``str_as_lit=True``).
    """
    if isinstance(node, ast.Constant):
        return str_is_col and isinstance(node.value, str)
    if isinstance(node, ast.UnaryOp):
        return _agg_yields_column(node.operand, str_is_col=False)
    if isinstance(node, ast.BinOp):
        return _agg_yields_column(node.left, str_is_col=False) or _agg_yields_column(
            node.right, str_is_col=False
        )
    if isinstance(node, ast.Compare):
        return any(_agg_yields_column(n, str_is_col=False) for n in [node.left, *node.comparators])
    if not isinstance(node, ast.Call) or not isinstance(node.func, ast.Attribute):
        return False
    method = node.func.attr
    receiver = node.func.value
    if isinstance(receiver, ast.Name) and receiver.id == "pl":
        # Top-level ``pl.<fn>(...)``.
        if method == "col":
            return True
        if method in ("lit", "len", "count") or agg_function_for(method) is not None:
            return False
        if method == "when":
            return any(_agg_yields_column(a) for a in node.args)
        if method in ("map_groups",):
            return _udf_list_wraps_in_agg(node)
        # Horizontal functions (``max_horizontal``, ``concat_list``,
        # ``concat_str``, ``struct`` ...): elementwise over their inputs.
        return any(_agg_yields_column(a) for a in node.args)
    if method in ("map_elements", "map_batches"):
        return _udf_list_wraps_in_agg(node)
    if method in ("then", "otherwise"):
        return _agg_yields_column(receiver) or any(_agg_yields_column(a) for a in node.args)
    if method == "alias":
        return _agg_yields_column(receiver)
    if isinstance(receiver, ast.Attribute) and receiver.attr in _EXPR_NAMESPACES:
        if receiver.attr == "str" and method in ("join", "concat"):
            return False
        if receiver.attr == "list" and method == "explode":
            return True
        return _agg_yields_column(receiver.value)
    if method in _AGG_REDUCING_METHODS:
        return False
    if method == "get":
        # ``get(<int>)`` picks one value; ``get([...])`` gathers a column.
        idx = _call_arg(node, position=0, name="index")
        return not (isinstance(idx, ast.Constant) and type(idx.value) is int) and (
            _agg_yields_column(receiver)
        )
    if method in _AGG_SCALAR_TO_COLUMN_METHODS:
        return True
    if _agg_yields_column(receiver):
        return True
    if method in _AGG_BINARY_METHODS:
        return any(_agg_yields_column(a, str_is_col=False) for a in node.args)
    return False


def _quantile_list_arg(call: ast.Call) -> bool:
    """True when ``Expr.quantile``'s ``quantile`` argument is a list / tuple
    literal (issue #170): polars then returns ``List(<quantile dtype>)``
    — one element per requested quantile, even for a one-element list
    (probed, polars 1.41.2 and 2.2.0)."""
    return isinstance(_call_arg(call, position=0, name="quantile"), (ast.List, ast.Tuple))


# ``GroupBy`` / ``LazyGroupBy`` shorthand methods (issue #169; probed, polars
# 1.41.2 and 2.2.0 — ``count`` is 1.x-only and reported as removed under 2.x
# before reaching the shorthand model).
_GROUPBY_SHORTHANDS: frozenset[str] = frozenset(
    {
        "all",
        "count",
        "first",
        "head",
        "last",
        "len",
        "max",
        "mean",
        "median",
        "min",
        "n_unique",
        "quantile",
        "sum",
        "tail",
    }
)


def _rolling_min_samples_total(
    method: str,
    call: ast.Call,
    const_int: Callable[[ast.expr | None], int | None] = _int_literal,
) -> bool:
    """True when a ``rolling_*`` call provably fills every row's window.

    Rows whose window holds fewer than ``min_samples`` (default:
    ``window_size``) non-null values are null (probed, polars 1.41.2). The
    window always contains the row itself, so an explicit ``min_samples``
    of 0/1 — or ``window_size=1`` with min_samples unset — makes the
    rolling output total on a non-null receiver. ``min_samples`` is
    keyword-only; ``min_periods`` is its deprecated pre-1.21 spelling
    (still accepted, with a warning). ``window_size`` is the first
    positional parameter except for ``rolling_quantile(quantile,
    interpolation, window_size, ...)``. Args resolve through ``const_int``
    (a literal, or — backlog B-5 — a name bound to an int constant);
    unresolvable values stay conservative (Nullable result). A literal
    ``min_samples<=1`` is total for ANY accepted window_size (probed:
    window_size=0 is an expanding window with no nulls; a negative
    window_size raises OverflowError before producing a frame).
    """
    ms_node = next(
        (kw.value for kw in call.keywords if kw.arg in ("min_samples", "min_periods")),
        None,
    )
    if ms_node is not None:
        return const_int(ms_node) in (0, 1)
    ws_position = 2 if method == "rolling_quantile" else 0
    return const_int(_call_arg(call, position=ws_position, name="window_size")) == 1


def _rolling_ddof_zero(
    call: ast.Call,
    const_int: Callable[[ast.expr | None], int | None] = _int_literal,
) -> bool:
    """Explicit ``ddof=0`` on ``rolling_std``/``rolling_var``.

    Unlike ``Expr.std``/``Expr.var``, the rolling variants take ``ddof``
    as keyword-only (probed signature, polars 1.41.2). The default
    ``ddof=1`` is null on 1-sample windows even with ``min_samples=1``;
    ``ddof=0`` restores totality (1-sample window -> 0.0). The arg
    resolves through ``const_int`` like the window args (backlog B-5).
    """
    ddof_node = next((kw.value for kw in call.keywords if kw.arg == "ddof"), None)
    return const_int(ddof_node) == 0


def _time_zone_arg_dtype(method: str, call_node: ast.Call | None, receiver: Datetime) -> DataType:
    """Result dtype of ``dt.replace_time_zone(...)`` / ``dt.convert_time_zone(...)``
    on a Datetime receiver (issue #50 collateral).

    Probed (polars 1.41.2): both methods yield ``Datetime[arg]`` for naive
    AND aware receivers, preserving the receiver's time unit (issue #66);
    ``replace_time_zone(None)`` strips the tz; ``convert_time_zone(None)``
    raises TypeError at expression-construction time ("argument
    'time_zone': 'None' is not an instance of 'str'"), so its silent
    Unknown is sound — no frame ever materializes.

    A non-literal time_zone stays Unknown deliberately (backlog B-6): the
    result is always SOME Datetime (or naive, if a variable None reaches
    ``replace_time_zone``), but ``types.Datetime`` equality/subtyping is
    exact on tz and has no "aware, tz unknown" wildcard, so any concrete
    claim would be a guess — a wrong precise type is worse than Unknown.
    """
    tz_node = _call_arg(call_node, position=0, name="time_zone")
    if isinstance(tz_node, ast.Constant):
        if isinstance(tz_node.value, str):
            return Datetime(tz=tz_node.value, unit=receiver.unit)
        if tz_node.value is None and method == "replace_time_zone":
            return Datetime(unit=receiver.unit)
    return Unknown()


# chrono offset directives: %z, %:z, %::z, %:::z, %#z. Probed (polars
# 1.41.2): a format literal containing ANY of them resolves the dtype to
# Datetime[UTC] — even when row-level parsing later fails (the error
# message names `datetime[μs, UTC]` as the target). Polars' own dtype
# resolution is substring-level: the escaped ``%%z`` also resolves to
# UTC (probed), so a plain scan — not an escape-aware one — is faithful.
_TZ_DIRECTIVE_RE = re.compile(r"%(?::{0,3}|#)z")

# chrono fractional-second directives: %f / %.f / %3f / %.3f / %6f / %.6f /
# %9f / %.9f. Probed (polars 1.41.2): the 3-digit forms resolve
# ``str.to_datetime`` to Datetime[ms] and the 9-digit forms to Datetime[ns];
# every other variant (and no directive at all) keeps the us default.
_FRACTION_DIRECTIVE_RE = re.compile(r"%\.?([369])?f")
_FRACTION_DIGIT_UNIT: dict[str | None, str] = {"3": "ms", "9": "ns"}


def _str_to_datetime_dtype(call_node: ast.Call | None) -> DataType:
    """Result dtype of ``str.to_datetime(...)`` (issues #50/#66 collateral).

    Probed (polars 1.41.2): no tz-affecting arguments -> naive Datetime;
    ``time_zone="X"`` (string literal) -> ``Datetime[X]``; a format literal
    containing an offset directive (``%z`` and its ``%:z`` / ``%::z`` /
    ``%:::z`` / ``%#z`` variants) -> ``Datetime[UTC]``. The unit defaults
    to us; ``time_unit=`` (string literal) wins, otherwise a fractional-
    second format directive selects it (``%.3f`` -> ms, ``%.9f`` -> ns).
    A non-literal ``time_zone`` / ``time_unit`` / format degrades to
    Unknown: the result is always SOME Datetime, but ``types.Datetime``
    equality/subtyping is exact on tz and unit and has no wildcard, so
    claiming the defaults would be a guess.
    """
    tz: str | None = None
    tz_from_kw = False
    unit: str | None = None
    if call_node is not None:
        for kw in call_node.keywords:
            if kw.arg == "time_zone":
                if isinstance(kw.value, ast.Constant):
                    if isinstance(kw.value.value, str):
                        tz = kw.value.value
                        tz_from_kw = True
                        continue
                    if kw.value.value is None:
                        continue  # explicit None — same as omitted
                return Unknown()
            if kw.arg == "time_unit":
                if isinstance(kw.value, ast.Constant):
                    if kw.value.value is None:
                        continue  # explicit None — the format decides
                    if isinstance(kw.value.value, str) and kw.value.value in TIME_UNITS:
                        unit = kw.value.value
                        continue
                return Unknown()
    fmt_node = _call_arg(call_node, position=0, name="format")
    if fmt_node is not None:
        fmt = _str_constant(fmt_node)
        if fmt is None:
            return Unknown()
        if not tz_from_kw and _TZ_DIRECTIVE_RE.search(fmt):
            tz = "UTC"
        if unit is None:
            match = _FRACTION_DIRECTIVE_RE.search(fmt)
            if match is not None:
                unit = _FRACTION_DIGIT_UNIT.get(match.group(1), "us")
    return Datetime(tz=tz, unit=unit if unit is not None else "us")


def _str_to_decimal_dtype(call_node: ast.Call | None) -> DataType:
    """Result dtype of ``str.to_decimal(...)`` (issue #61).

    Probed (polars 1.41.2): ``scale`` is keyword-only and required on the
    expression namespace — ``to_decimal(scale=N)`` yields ``Decimal(38, N)``
    (precision is polars' default 38). A positional or missing scale raises
    TypeError before any frame exists, and a non-literal scale is
    unknowable — all of those degrade to Unknown rather than claiming a
    fixed scale (the issue #61 false positive was a hardcoded
    ``Decimal(38, 0)``).
    """
    if call_node is not None:
        for kw in call_node.keywords:
            if kw.arg == "scale":
                v = kw.value
                if (
                    isinstance(v, ast.Constant)
                    and isinstance(v.value, int)
                    and not isinstance(v.value, bool)
                ):
                    return Decimal(DECIMAL_DEFAULT.precision, v.value)
                return Unknown()
    return Unknown()


# ``dt.epoch`` time_unit literals and their probed return dtypes (issue
# #73). Probed (polars 1.41.2): "ns"/"us"/"ms"/"s" -> Int64 but "d" ->
# Int32 (days since epoch) — on every accepting receiver (Date and
# Datetime at any unit/tz behave identically). Any other literal raises
# ValueError at expression-construction time.
_EPOCH_UNIT_DTYPES: dict[str, DataType] = {
    "ns": Int64(),
    "us": Int64(),
    "ms": Int64(),
    "s": Int64(),
    "d": Int32(),
}


def _dt_epoch_dtype(call_node: ast.Call | None) -> DataType:
    """Result dtype of ``dt.epoch(...)`` (issue #73).

    The return dtype depends on the ``time_unit`` argument (positional or
    keyword, probed): see ``_EPOCH_UNIT_DTYPES``; the no-arg default is
    "us" -> Int64. A non-literal time_unit is unknowable and an invalid
    literal never reaches a frame — both degrade to Unknown rather than
    claiming Int64 (the issue #73 false positive was a fixed table entry).
    """
    unit_node = _call_arg(call_node, position=0, name="time_unit")
    if unit_node is None:
        return Int64()  # default time_unit="us"
    unit = _str_constant(unit_node)
    if unit is not None and unit in _EPOCH_UNIT_DTYPES:
        return _EPOCH_UNIT_DTYPES[unit]
    return Unknown()


def _str_list_or_tuple(node: ast.expr) -> list[str] | None:
    if isinstance(node, (ast.List, ast.Tuple)):
        out: list[str] = []
        for elt in node.elts:
            s = _str_constant(elt)
            if s is None:
                return None
            out.append(s)
        return out
    return None


def _flatten_expr_args(args: list[ast.expr]) -> list[ast.expr]:
    """Flatten list/tuple literal arguments into their elements.

    Multi-expression helpers (``pl.struct``, ``pl.coalesce``,
    ``pl.concat_str``, ``pl.sum_horizontal``, ...) accept both varargs and a
    list of expressions: ``pl.struct(pl.col("a"), pl.col("b"))`` ≡
    ``pl.struct([pl.col("a"), pl.col("b")])``. Expanding top-level
    ``ast.List`` / ``ast.Tuple`` args lets the caller analyze both forms
    uniformly (issue #16). MIXED forms (a list/tuple literal next to other
    positional args) never reach this helper — they are flagged pple-list-literal-misuse by
    ``_mixed_list_args`` first (issue #59).
    """
    out: list[ast.expr] = []
    for arg in args:
        if isinstance(arg, (ast.List, ast.Tuple)):
            out.extend(arg.elts)
        else:
            out.append(arg)
    return out


def _flatten_column_args(args: list[ast.expr]) -> list[ast.expr]:
    """Flatten the positional-argument forms of ``select`` / ``with_columns``.

    polars treats these as equivalent (issue #97): a flat varargs list, a
    single list/tuple of expressions, and the unpacked spreads of either:

        df.with_columns(e1, e2)        # varargs
        df.with_columns([e1, e2])      # list literal
        df.with_columns((e1, e2))      # tuple literal
        df.with_columns(*[e1, e2])     # starred list
        df.with_columns(*(e1, e2))     # starred tuple

    A ``*name`` whose value is not a literal list/tuple stays as-is (the
    sequence is uninferable; it degrades downstream rather than crashing).
    """
    out: list[ast.expr] = []
    for arg in args:
        inner = arg.value if isinstance(arg, ast.Starred) else arg
        if isinstance(inner, (ast.List, ast.Tuple)):
            out.extend(inner.elts)
        else:
            out.append(arg)
    return out


def _expand_dict_kwargs(keywords: list[ast.keyword]) -> list[ast.keyword]:
    """Expand ``**{"name": expr}`` dict-unpacking into ``name=expr`` keywords.

    polars treats ``with_columns(**{"a": expr})`` identically to
    ``with_columns(a=expr)`` (issue #97). A ``**name`` whose value is not a
    literal dict, or a dict with any non-string-constant key, is left as-is
    (the keyword name is unknowable; it degrades downstream).
    """
    out: list[ast.keyword] = []
    for kw in keywords:
        if kw.arg is None and isinstance(kw.value, ast.Dict):
            synthetic: list[ast.keyword] = []
            resolvable = bool(kw.value.keys)
            for key_node, val_node in zip(kw.value.keys, kw.value.values, strict=True):
                if isinstance(key_node, ast.Constant) and isinstance(key_node.value, str):
                    synthetic.append(ast.keyword(arg=key_node.value, value=val_node))
                else:
                    resolvable = False
                    break
            if resolvable:
                out.extend(synthetic)
                continue
        out.append(kw)
    return out


# The ``pl.*`` helpers that accept either varargs or one list of
# expressions — exactly the issue-#16 flatten consumers handled in
# ``_analyze_pl_func``. ``pl.format`` takes a template string first but is
# probed to crash the same way when a list literal follows it.
_MULTI_EXPR_HELPERS: frozenset[str] = frozenset(
    {
        "struct",
        "coalesce",
        "concat_str",
        "format",
        "concat_list",
        "sum_horizontal",
        "min_horizontal",
        "max_horizontal",
        "mean_horizontal",
    }
)


def _mixed_list_args(args: list[ast.expr]) -> bool:
    """True when a list/tuple literal is mixed with other positional args.

    Probed (polars 1.41.2; issue #59) for every multi-expression helper:
    the mix is never flattened at runtime — an expression-bearing list
    raises TypeError ("Nested object types"); a string-only list either
    raises (coalesce / concat_str / horizontal: supertype failure) or
    misparses as a nested *literal* column (struct / concat_list). A single
    list/tuple argument (with or without keyword args) is the supported
    sequence form and stays exempt.
    """
    return len(args) > 1 and any(isinstance(arg, (ast.List, ast.Tuple)) for arg in args)


def _regex_col_pattern(node: ast.expr) -> str | None:
    """Return the regex pattern of a ``pl.col("^...$")`` regex selector, else None.

    polars treats a SINGLE ``pl.col`` string argument that BOTH starts with
    ``^`` AND ends with ``$`` as a regex over the input column names (issue
    #111), expanding to every column whose name matches. A bare ``"a"`` or a
    one-sided ``"^a"`` / ``"a$"`` is still a literal column name and is NOT a
    regex — so this returns ``None`` for those. Only the exact-anchored form
    is recognised; the caller matches it against the known column names with
    ``re.search`` (polars' own semantics).

    Multi-argument / list ``pl.col("^a$", "b")`` is left to the literal
    plural path: polars only treats the regex form specially for a SINGLE
    string argument.
    """
    if not isinstance(node, ast.Call):
        return None
    if not isinstance(node.func, ast.Attribute) or node.func.attr != "col":
        return None
    if not (isinstance(node.func.value, ast.Name) and node.func.value.id == "pl"):
        return None
    if len(node.args) != 1 or node.keywords:
        return None
    pattern = _str_constant(node.args[0])
    if pattern is None:
        return None
    if pattern.startswith("^") and pattern.endswith("$"):
        return pattern
    return None


def _regex_matched_columns(pattern: str, frame: FrameType) -> list[str] | None:
    """Column names of ``frame`` matching ``pattern`` (``re.search`` order).

    Matches polars' regex column-selection semantics: an unanchored
    ``re.search`` over each known column name, preserving declaration order.
    Returns ``None`` if the pattern fails to compile (a malformed regex is
    unresolvable statically — degrade to leniency rather than crash).
    """
    try:
        rx = re.compile(pattern)
    except re.error:
        return None
    return [c for c in frame.columns if rx.search(c) is not None]


# polars.selectors return-type predicates by selector name.
_SELECTOR_NUMERIC = (
    Int8,
    Int16,
    Int32,
    Int64,
    Int128,
    UInt8,
    UInt16,
    UInt32,
    UInt64,
    UInt128,
    Float16,
    Float32,
    Float64,
)
_SELECTOR_INTEGER = (Int8, Int16, Int32, Int64, Int128, UInt8, UInt16, UInt32, UInt64, UInt128)
_SELECTOR_FLOAT = (Float16, Float32, Float64)
_SELECTOR_TEMPORAL = (Date, Datetime, Duration)


def _selector_dtype_filter(name: str):
    """Return a predicate ``(DataType) -> bool`` for selector ``cs.<name>()``."""
    base_map = {
        "numeric": _SELECTOR_NUMERIC,
        "integer": _SELECTOR_INTEGER,
        "float": _SELECTOR_FLOAT,
        "string": (Utf8,),
        "boolean": (Boolean,),
        "temporal": _SELECTOR_TEMPORAL,
    }
    target = base_map.get(name)
    if target is None:
        return None

    def _match(dtype: DataType) -> bool:
        inner = dtype.inner if isinstance(dtype, Nullable) else dtype
        return isinstance(inner, target)

    return _match


def _resolve_selector(node: ast.expr, frame: FrameType) -> list[str] | None:
    """Resolve a ``polars.selectors`` (``cs.*``) call to a list of column names.

    Returns ``None`` if the node isn't a recognised selector. Also handles
    selector algebra:
    - ``cs.a | cs.b``: union
    - ``cs.a & cs.b``: intersection
    - ``cs.a - cs.b``: difference (left minus right)
    - ``~cs.a``: complement (every column not matched by ``cs.a``)
    - ``cs.exclude(names_or_selector)``: shorthand for ``~`` against a name
      list or another selector.
    """
    # Selector algebra — recurse into operands first so ``cs.numeric() - cs.by_name(...)``
    # works regardless of how deeply nested the operators are.
    if isinstance(node, ast.BinOp):
        left = _resolve_selector(node.left, frame)
        right = _resolve_selector(node.right, frame)
        if left is None or right is None:
            return None
        right_set = set(right)
        if isinstance(node.op, ast.BitOr):
            seen: set[str] = set()
            out: list[str] = []
            for c in [*left, *right]:
                if c not in seen:
                    seen.add(c)
                    out.append(c)
            return out
        if isinstance(node.op, ast.BitAnd):
            return [c for c in left if c in right_set]
        if isinstance(node.op, ast.Sub):
            return [c for c in left if c not in right_set]
        return None

    if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.Invert):
        sub = _resolve_selector(node.operand, frame)
        if sub is None:
            return None
        excluded = set(sub)
        return [c for c in frame.columns if c not in excluded]

    if not isinstance(node, ast.Call):
        return None
    if not isinstance(node.func, ast.Attribute):
        return None
    if not isinstance(node.func.value, ast.Name):
        return None

    # ``pl.all()`` / ``pl.exclude(...)`` are selector-flavored top-level
    # expressions with the same column-set semantics as ``cs.all()`` /
    # ``cs.exclude(...)`` (issue #20).
    if node.func.value.id == "pl":
        # ``pl.col("^...$")`` is a regex over the input column names (issue
        # #111) — expand to the matching set, exactly like a ``cs.*``
        # selector. Only a single ``^...$``-anchored string is a regex; a
        # literal name / plural form is handled elsewhere.
        pattern = _regex_col_pattern(node)
        if pattern is not None:
            return _regex_matched_columns(pattern, frame)
        if node.func.attr == "col" and node.args:
            # ``pl.col(<dtype>)`` / ``pl.col(<dtype1>, <dtype2>)`` selects every
            # column of that dtype, like ``cs.by_dtype`` (issue #142). Resolve
            # only when every argument is a dtype; a string name / regex is
            # handled elsewhere, so a non-dtype arg falls through.
            dtype_targets: list[DataType] = []
            all_dtypes = True
            for arg in node.args:
                elts = arg.elts if isinstance(arg, (ast.List, ast.Tuple)) else [arg]
                for inner_arg in elts:
                    resolved = _resolve_pl_dtype(inner_arg)
                    if resolved is None:
                        all_dtypes = False
                        break
                    dtype_targets.append(resolved)
                if not all_dtypes:
                    break
            if all_dtypes and dtype_targets:

                def _col_by_dtype(dtype: DataType) -> bool:
                    inner = dtype.inner if isinstance(dtype, Nullable) else dtype
                    return any(inner == t for t in dtype_targets)

                return [c for c, spec in frame.columns.items() if _col_by_dtype(spec.dtype)]
        if node.func.attr == "all":
            # Only the no-arg form selects columns; ``pl.all("col")`` is the
            # "all values truthy" boolean aggregation — leave it to
            # expression analysis.
            if node.args:
                return None
            return list(frame.columns.keys())
        if node.func.attr == "exclude":
            # String constants and list/tuple-of-string args only; anything
            # else (variables, dtypes, nested selectors) is unresolvable
            # here and falls through to expression analysis.
            excluded: set[str] = set()
            for arg in node.args:
                single = _str_constant(arg)
                multi = _str_list_or_tuple(arg)
                if single is not None:
                    excluded.add(single)
                elif multi is not None:
                    excluded.update(multi)
                else:
                    return None
            return [c for c in frame.columns if c not in excluded]
        return None

    if node.func.value.id != "cs":
        return None
    name = node.func.attr

    if name == "all":
        return list(frame.columns.keys())

    pred = _selector_dtype_filter(name)
    if pred is not None:
        return [c for c, spec in frame.columns.items() if pred(spec.dtype)]

    if name == "by_name":
        out: list[str] = []
        for arg in node.args:
            single = _str_constant(arg)
            multi = _str_list_or_tuple(arg)
            if single is not None:
                out.append(single)
            elif multi is not None:
                out.extend(multi)
        return out

    if name == "by_dtype":
        targets: list[DataType] = []
        for arg in node.args:
            multi_args: list[ast.expr] = (
                list(arg.elts) if isinstance(arg, (ast.List, ast.Tuple)) else [arg]
            )
            for inner_arg in multi_args:
                resolved = _resolve_pl_dtype(inner_arg)
                if resolved is not None:
                    targets.append(resolved)
        if not targets:
            return []

        def _matches(dtype: DataType) -> bool:
            inner = dtype.inner if isinstance(dtype, Nullable) else dtype
            return any(inner == t for t in targets)

        return [c for c, spec in frame.columns.items() if _matches(spec.dtype)]

    if name in ("starts_with", "ends_with", "contains"):
        if not node.args:
            return []
        needle = _str_constant(node.args[0])
        if needle is None:
            return []
        if name == "starts_with":
            return [c for c in frame.columns if c.startswith(needle)]
        if name == "ends_with":
            return [c for c in frame.columns if c.endswith(needle)]
        return [c for c in frame.columns if needle in c]

    if name == "matches":
        # ``cs.matches(pat)`` always treats ``pat`` as a regex (no ``^...$``
        # requirement) — select known columns whose name matches it via
        # ``re.search`` (polars' semantics: ``cs.matches("^a_")`` selects
        # ``a_x``, ``a_y``). A non-literal / malformed pattern is
        # unresolvable statically (returns ``None`` -> degrade to leniency).
        if not node.args:
            return []
        pattern = _str_constant(node.args[0])
        if pattern is None:
            return None
        return _regex_matched_columns(pattern, frame)

    if name == "exclude":
        # ``cs.exclude("a", "b")``, ``cs.exclude(["a", "b"])``, or
        # ``cs.exclude(cs.<other_selector>())``. The result is every column
        # that does *not* match the inner specification.
        excluded: set[str] = set()
        for arg in node.args:
            single = _str_constant(arg)
            multi = _str_list_or_tuple(arg)
            if single is not None:
                excluded.add(single)
            elif multi is not None:
                excluded.update(multi)
            else:
                inner = _resolve_selector(arg, frame)
                if inner is not None:
                    excluded.update(inner)
        return [c for c in frame.columns if c not in excluded]

    if name in ("first", "last"):
        if not frame.columns:
            return []
        cols = list(frame.columns.keys())
        return [cols[0]] if name == "first" else [cols[-1]]

    return None


def _is_match_all_regex(pattern: str) -> bool:
    """True when a ``pl.col`` regex pattern matches EVERY column name.

    ``^.*$`` (and trivial equivalents like ``^.*?$`` / ``^[\\s\\S]*$``) select
    every column, so a ``select`` of one preserves the row variable (issue
    #111). We answer conservatively: only a literally match-everything pattern
    counts as match-all. A pattern that fails to compile is NOT treated as
    match-all (it could narrow), and any anchored pattern that rejects even one
    synthetic probe name is a narrowing regex.
    """
    try:
        rx = re.compile(pattern)
    except re.error:
        return False
    # ``fullmatch`` is wrong here — polars uses ``re.search``; a pattern that
    # searches-matches every conceivable name is match-all. Probe a spread of
    # names a caller extra could plausibly carry; if any is NOT matched the
    # pattern narrows. (The empty string guards anchored ``^...$`` patterns
    # that still require at least one char.)
    probes = ("", "a", "id", "tmp_junk", "x_1", "COL", "a.b", "\x00__rowvar_0__")
    return all(rx.search(p) is not None for p in probes)


# A selector/regex classification used by the @rowpoly preservation check
# (pple-rowpoly-not-preserved). ``select`` / ``drop`` reductions are sound to leave UNFLAGGED only
# when they touch an explicit set of KNOWN column names — an unknown caller
# extra can never fall on the dropped side. A reduction keyed by a PREDICATE
# (regex / dtype / name-pattern selector) could match (drop, for ``drop``) or
# miss (drop, for ``select``) an unknown extra, so it is not provably
# preserving. ``"all"`` = selects every column; ``"literal"`` = an enumerable
# set of explicit names; ``"predicate"`` = a property-based match an unknown
# extra could satisfy/fail; ``None`` = not a recognised selector/regex form.
_SelectorClass = Literal["all", "literal", "predicate"]
_PREDICATE_SELECTOR_NAMES = frozenset(
    {
        "numeric",
        "integer",
        "float",
        "string",
        "boolean",
        "temporal",
        "by_dtype",
        "starts_with",
        "ends_with",
        "contains",
        "matches",
        "first",
        "last",
    }
)


def _classify_selector(node: ast.expr) -> _SelectorClass | None:
    """Classify a single ``select`` / ``drop`` argument for the pple-rowpoly-not-preserved guard.

    Frame-independent on purpose: the question is whether the argument's
    SHAPE could touch an unknown caller extra, not which known columns it
    happens to hit. ``pl.all()`` / ``cs.all()`` / the ``^.*$`` regex are
    match-all (``"all"``); an exclude/by_name over explicit literal names is
    ``"literal"``; every dtype / name-pattern / non-match-all-regex selector is
    ``"predicate"``. Returns ``None`` for anything not recognised as a selector
    or regex (a plain literal name, an arbitrary expression) — the caller maps
    that to the conservative default for the method.
    """
    # Selector algebra: union/intersection/difference/complement. Each operator
    # composes the operand classes by what the RESULT set can be, not by a
    # blanket "any predicate -> predicate" (that would mis-flag ``cs.x |
    # cs.all()``, which is still all-columns).
    if isinstance(node, ast.BinOp) and isinstance(node.op, (ast.BitOr, ast.BitAnd, ast.Sub)):
        left = _classify_selector(node.left)
        right = _classify_selector(node.right)
        if left is None or right is None:
            return None
        if isinstance(node.op, ast.BitOr):
            # Union: superset of both. With ``all`` it is all-columns; else a
            # predicate operand makes the union predicate-shaped; two literal
            # name sets union to a literal name set.
            if "all" in (left, right):
                return "all"
            return "predicate" if "predicate" in (left, right) else "literal"
        if isinstance(node.op, ast.BitAnd):
            # Intersection: subset of both. Bounded by an enumerable name set
            # if EITHER operand is literal; else predicate; else all & all.
            if "literal" in (left, right):
                return "literal"
            return "predicate" if "predicate" in (left, right) else "all"
        # Difference (left - right): subset of ``left``, so the result's
        # character follows the left operand. ``all - literal`` is a literal
        # exclude (keeps every other column incl. unknowns); ``all - predicate``
        # drops the predicate's (possibly-unknown) matches.
        if left == "literal":
            return "literal"
        if left == "all":
            return "literal" if right == "literal" else "predicate"
        return "predicate"
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.Invert):
        sub = _classify_selector(node.operand)
        if sub is None:
            return None
        # ``~cs.all()`` selects nothing (drops everything -> predicate); the
        # complement of a literal name set keeps every OTHER column incl.
        # unknown extras -> literal; the complement of a predicate is a
        # predicate.
        if sub == "all":
            return "predicate"
        return sub

    if not isinstance(node, ast.Call) or not isinstance(node.func, ast.Attribute):
        return None
    if not isinstance(node.func.value, ast.Name):
        return None
    ns = node.func.value.id
    attr = node.func.attr

    if ns == "pl":
        # ``pl.col("^...$")``: match-all regex preserves; any other anchored
        # regex narrows.
        pattern = _regex_col_pattern(node)
        if pattern is not None:
            return "all" if _is_match_all_regex(pattern) else "predicate"
        if attr == "all" and not node.args:
            return "all"
        if attr == "exclude":
            return _classify_exclude_args(node.args)
        return None

    if ns != "cs":
        return None
    if attr == "all":
        return "all"
    if attr in _PREDICATE_SELECTOR_NAMES:
        return "predicate"
    if attr == "by_name":
        # An explicit set of literal names (or a nested selector arg). Pure
        # literal-name args are ``"literal"``; a nested selector promotes.
        return _classify_exclude_args(node.args)
    if attr == "exclude":
        return _classify_exclude_args(node.args)
    return None


def _classify_exclude_args(args: list[ast.expr]) -> _SelectorClass | None:
    """Classify the args of an ``exclude`` / ``by_name`` form for pple-rowpoly-not-preserved.

    All args are explicit literal column names -> ``"literal"``. Any arg is an
    anchored ``^...$`` regex string, or a nested predicate selector ->
    ``"predicate"`` (it could match an unknown extra). An unresolvable arg (a
    variable, an unexpected node) -> ``None`` (caller defaults conservatively).
    """
    if not args:
        # ``pl.exclude()`` / ``cs.by_name()`` with no args: nothing excluded /
        # selected — treat as not-recognised so the caller defaults.
        return None
    result: _SelectorClass = "literal"
    for arg in args:
        single = _str_constant(arg)
        multi = _str_list_or_tuple(arg)
        names: list[str] = []
        if single is not None:
            names = [single]
        elif multi is not None:
            names = list(multi)
        else:
            # A nested selector argument (``cs.exclude(cs.numeric())``) or an
            # unresolvable expression.
            nested = _classify_selector(arg)
            if nested is None:
                return None
            if nested != "literal":
                result = "predicate"
            continue
        for nm in names:
            # polars treats a ``^...$``-anchored string as a regex in
            # exclude/col; a plain string is an exact column name.
            if nm.startswith("^") and nm.endswith("$"):
                result = "predicate"
    return result


def _reduction_drops_unknown_extras(node: ast.Call, method: Literal["select", "drop"]) -> bool:
    """True when a ``select``/``drop`` call could drop an unknown caller extra.

    The @rowpoly preservation guard (pple-rowpoly-not-preserved): a reduction is provably
    preserving ONLY when it touches an explicit set of KNOWN column names.

    - ``select(<predicate>)`` keeps only the predicate's matches, so any
      unknown extra NOT matching it is dropped -> not preserving. A literal
      ``select`` (named columns / ``pl.exclude("name")``) either produces a
      closed frame the sentinel probe already catches, or (the literal exclude)
      keeps every OTHER column incl. unknown extras -> preserving here.
    - ``drop(<predicate>)`` removes the predicate's matches, so an unknown
      extra that DOES match is dropped -> not preserving. ``drop("name")``
      removes only the named column -> preserving.
    - An all-columns form (``pl.all()`` / ``cs.all()`` / ``^.*$``) keeps
      everything under ``select`` (preserving) but drops everything under
      ``drop`` (not preserving).

    Multi-arg ``select(cs.numeric(), "id")`` keeps numeric + id; a non-numeric
    unknown extra is still dropped, so ANY predicate arg flags — UNLESS some
    arg is an all-columns form (``select(cs.numeric(), pl.all())`` keeps all).
    Conservative on uncertainty: an unrecognised arg form does NOT flag (we
    cannot prove a drop), which keeps the residual false negative over a false
    positive.
    """
    classes: list[_SelectorClass | None] = [_classify_selector(arg) for arg in node.args]
    if method == "select":
        # An all-columns arg subsumes the rest -> keeps everything.
        if any(c == "all" for c in classes):
            return False
        return any(c == "predicate" for c in classes)
    # drop: an all-columns form drops everything; a predicate form drops its
    # (possibly-unknown) matches.
    return any(c in ("all", "predicate") for c in classes)


def _row_var_drop_node(
    input_frame: FrameType,
    node: ast.Call,
    method: Literal["select", "drop"],
    this_reduces: bool,
) -> tuple[object, str] | None:
    """The single ``(reducing-call, method)`` to attribute a row-variable drop to.

    Used by the @rowpoly ``drops=`` relaxation: the preservation check (pple-rowpoly-not-preserved)
    compares the body's reduction against the declared ``drops=`` selector, so
    it must know WHICH reduction caused the drop. Returns ``(node, method)`` only
    when THIS ``select`` / ``drop`` is the SOLE reduction — i.e. it reduces and
    the receiver was not already row-variable-dropped. If a prior reduction
    already marked the receiver, two stacked predicate reductions are in play and
    the drop is no longer attributable to one selector: return ``None`` so the
    relaxation cannot prove containment and conservatively keeps flagging. A
    non-reducing call returns ``None`` (its receiver's node, if any, is carried
    forward by ``_lazy_like`` instead)."""
    if this_reduces and not input_frame.row_var_dropped:
        return (node, method)
    return None


# =============================================================================
# Data structures for function registry
# =============================================================================


@dataclass
class FunctionSignature:
    """Type signature for a function with ``DataFrame[Schema]`` annotations."""

    name: str
    parameters: dict[str, tuple[int, FrameType]]  # param_name -> (position, type)
    return_type: FrameType | None
    lineno: int
    # Row-variable name from a positional ``@rowpoly("R")`` decorator (C-14),
    # else None. When set, a call site threads the caller's extra columns
    # (beyond the declared parameter schema) into the result with real dtypes.
    row_var: str | None = None
    # Per-parameter row variables from ``@rowpoly(a="R1", b="R2")`` (Tier 5):
    # param name -> row-variable name. Threads each named parameter's extras.
    param_row_vars: dict[str, str] = field(default_factory=dict)
    # Declared ``drops=`` restriction of a positional ``@rowpoly("R", drops=...)``
    # (the selector/regex AST node), else None. Names the pattern-class of caller
    # extras the helper intentionally removes: relaxes the pple-rowpoly-not-preserved preservation
    # check for that pattern and is excluded from the threaded caller extras.
    rowpoly_drops: ast.expr | None = None

    def get_param_by_position(self, position: int) -> tuple[str, FrameType] | None:
        """Get parameter info by position."""
        for name, (idx, frame_type) in self.parameters.items():
            if idx == position:
                return (name, frame_type)
        return None


@dataclass
class FunctionInfo:
    """Information about a function (typed or untyped)."""

    name: str
    node: ast.FunctionDef | ast.AsyncFunctionDef  # AST node for body analysis
    signature: FunctionSignature | None  # None if untyped
    inferred_returns: dict[tuple, FrameType] = field(default_factory=dict)
    # True for a helper resolved from a project-local ``from X import f``
    # import (issue #112). The helper's own file is where its @rowpoly
    # preservation (pple-rowpoly-not-preserved) fires; analyzing ONLY the caller never runs that
    # check, so the call site must not trust the @rowpoly marker blindly.
    imported: bool = False
    # For an imported @rowpoly helper, the result of running the preservation
    # check on its (cross-module) def at registration time. ``None`` means it
    # was not checked (not an imported rowpoly helper, or it has no row
    # variable to verify); an EMPTY list means it provably preserves; a
    # NON-EMPTY list holds the pple-rowpoly-not-preserved strings of the drops found — the call
    # site must NOT thread such a helper and surfaces pplw-rowpoly-not-threaded instead.
    rowpoly_preservation: list[str] | None = None


@dataclass
class FunctionRegistry:
    """Registry of all functions in a file."""

    functions: dict[str, FunctionInfo] = field(default_factory=dict)
    # Names of untyped functions whose body is currently being inlined by
    # ``_analyze_untyped_function``. Shared across the nested body analyzers
    # (they all carry the same registry) so a directly or mutually recursive
    # untyped helper is detected and its return type left uninferable instead
    # of recursing without bound. Pre-existing latent risk, surfaced once the
    # out-of-function passes (issue #110) start inlining from module / main
    # scopes in files full of untyped mutually-recursive helpers.
    analyzing: set[str] = field(default_factory=set)

    def register(self, info: FunctionInfo) -> None:
        """Register a function."""
        self.functions[info.name] = info

    def get(self, name: str) -> FunctionInfo | None:
        """Get function info by name."""
        return self.functions.get(name)

    def has_signature(self, name: str) -> bool:
        """Check if function has a type signature."""
        info = self.functions.get(name)
        return info is not None and info.signature is not None


@dataclass
class ClassRegistry:
    """Registry of class methods, keyed by ``(class_name, method_name)``.

    Classes share a flat name → method map at the module scope; nested
    classes aren't supported (rare in DataFrame pipeline code, and the
    extra plumbing would obscure what this registry exists for: looking
    up ``self.foo()`` / ``ClassName().foo()`` to recover an annotated
    return type).
    """

    classes: dict[str, dict[str, FunctionInfo]] = field(default_factory=dict)
    # Frame-typed instance attributes per class (issue #104): ``self.<attr>``
    # bound in ``__init__`` from a frame-annotated parameter, so a sibling
    # method's ``acc = self.<attr>`` resolves instead of being dropped.
    class_attrs: dict[str, dict[str, FrameType]] = field(default_factory=dict)
    # Local (``ast.Name``) base classes per class, for MRO-walking inherited
    # instance attributes (issue #105).
    class_bases: dict[str, list[str]] = field(default_factory=dict)

    def register_method(self, class_name: str, info: FunctionInfo) -> None:
        self.classes.setdefault(class_name, {})[info.name] = info

    def get_method(self, class_name: str, method_name: str) -> FunctionInfo | None:
        methods = self.classes.get(class_name)
        if methods is None:
            return None
        return methods.get(method_name)

    def attrs_for(self, class_name: str | None) -> dict[str, FrameType]:
        """Frame-typed instance attributes visible to ``class_name``'s methods,
        merged along the local base-class chain (issue #105). A subclass's own
        ``__init__`` attribute shadows an inherited one of the same name; the
        walk is breadth-first and cycle-safe.
        """
        if class_name is None:
            return {}
        order: list[str] = []
        seen: set[str] = set()
        queue = [class_name]
        while queue:
            cls = queue.pop(0)
            if cls in seen:
                continue
            seen.add(cls)
            order.append(cls)
            queue.extend(self.class_bases.get(cls, []))
        # Apply farthest base first so nearer (subclass) attrs win.
        merged: dict[str, FrameType] = {}
        for cls in reversed(order):
            merged.update(self.class_attrs.get(cls, {}))
        return merged

    def __contains__(self, class_name: str) -> bool:
        return class_name in self.classes


# =============================================================================
# Type compatibility checking
# =============================================================================


def _is_column_subtype(actual: DataType, expected: DataType) -> bool:
    """Check if actual is a subtype of expected.

    Rules:
    - T is subtype of T
    - T is subtype of Nullable[T]
    - Nullable[T] is NOT subtype of T
    - Unknown is compatible with everything in both directions (gradual
      typing: uncertainty must not error), even ``Nullable[Unknown]`` vs a
      non-nullable expected type.
    """
    actual_base = actual.inner if isinstance(actual, Nullable) else actual
    expected_base = expected.inner if isinstance(expected, Nullable) else expected
    if isinstance(actual_base, Unknown) or isinstance(expected_base, Unknown):
        return True

    if actual == expected:
        return True

    # Nullable actual cannot fill a non-nullable expected slot.
    if isinstance(actual, Nullable) and not isinstance(expected, Nullable):
        return False

    # Patito acceptance group on the expected side (ADR-0010): the slot accepts
    # any of a set of dtypes (``int`` -> any integer width, ``float`` -> any
    # float, ``Literal[str]`` -> String/Enum). A concrete actual satisfies it
    # when it is a subtype of any member; group-vs-group is member-subset. This
    # mirrors the return-boundary checker's ``_subtype_verdict`` so ``validate()``
    # arguments and function-call arguments normalize abstract families the same
    # way (issue #150). ``datetime``/``timedelta`` groups are temporal-class
    # wildcards (any unit/tz), matching ``checker._subtype_verdict``.
    if isinstance(expected_base, DataTypeGroup):
        if isinstance(actual_base, DataTypeGroup):
            return actual_base.members <= expected_base.members
        for member in expected_base.members:
            if isinstance(member, Datetime) and isinstance(actual_base, Datetime):
                return True
            if isinstance(member, Duration) and isinstance(actual_base, Duration):
                return True
            if _is_column_subtype(actual_base, member):
                return True
        return False

    # List / Array containers: compare element types with the same rules so
    # the Unknown leniency reaches nested dtypes (e.g. List[Unknown] from
    # an un-inferable ``list.eval`` body vs a declared List[T]). Array vs
    # List falls through to False — probed (issue #53): the containers are
    # not mutually substitutable.
    if isinstance(actual_base, ListT) and isinstance(expected_base, ListT):
        return _is_column_subtype(actual_base.inner, expected_base.inner)
    if isinstance(actual_base, Array) and isinstance(expected_base, Array):
        return _is_column_subtype(actual_base.inner, expected_base.inner)

    # Non-nullable is subtype of nullable with same base
    if isinstance(expected, Nullable) and not isinstance(actual, Nullable):
        return actual_base == expected_base

    return False


def _is_frame_subtype(actual: FrameType, expected: FrameType) -> bool:
    """Check if actual FrameType is subtype of expected.

    Rules:
    - actual must contain every required column expected has — unless
      ``actual`` is an open frame (``rest`` is not None), whose unknown
      extra columns may satisfy the requirement
    - For columns present on both sides, the actual dtype must be a subtype
      and an actual optional column cannot satisfy a required expected column
    - When ``expected.coerce`` is True (Pandera ``Config.coerce``),
      coercible numeric dtype differences are tolerated — ``pa.check_types``
      coerces input frames at call time
    - actual may have extra columns unless ``expected.strict`` is True
    """
    # Deferred import: checker imports analyzer at module level, so a
    # top-level import here would create a cycle.
    from polypolarism.checker import _is_coercible_difference

    for col_name, expected_spec in expected.columns.items():
        actual_spec = actual.columns.get(col_name)
        if actual_spec is None:
            # ``lacks``: closed-and-missing, or provably removed on an
            # open frame (negative knowledge, issue #78).
            if expected_spec.required and actual.lacks(col_name):
                return False
            continue
        if expected_spec.required and not actual_spec.required:
            return False
        if not _is_column_subtype(actual_spec.dtype, expected_spec.dtype):
            if expected.coerce and _is_coercible_difference(actual_spec.dtype, expected_spec.dtype):
                continue
            return False
    if expected.strict:
        for col_name, actual_spec in actual.columns.items():
            # Only REQUIRED extras are provable; an Optional column may be
            # absent at runtime (issue #84).
            if col_name not in expected.columns and actual_spec.required:
                return False
    return True


# =============================================================================
# Analysis result
# =============================================================================


@dataclass
class TraceEvent:
    """One step of the inference trace (``--verbose``): where, what, and
    the frame type the step produced. ``result`` is rendered eagerly —
    frames mutate in place (backward narrowing pins columns), so a live
    reference would show the final state, not the state at this step."""

    lineno: int
    col: int
    label: str  # e.g. "param df", "widened = …", "df.with_columns(…)"
    result: str  # FrameType.render() snapshot


@dataclass
class FunctionAnalysis:
    """Result of analyzing a single function."""

    name: str
    lineno: int  # Line number of function definition (1-indexed)
    end_lineno: int  # End line number of function definition (1-indexed)
    input_types: dict[str, FrameType]
    declared_return_type: FrameType | None
    inferred_return_type: FrameType | None
    errors: list[str] = field(default_factory=list)
    # Non-fatal advisories: situations where polypolarism can't precisely
    # check the code and the user could fix that by adding an annotation
    # or an explicit dtype. Does not affect ``has_errors``.
    warnings: list[str] = field(default_factory=list)
    # Inference trace (empty unless analyzed with ``collect_trace=True``).
    trace: list[TraceEvent] = field(default_factory=list)
    # Every return point as ``(lineno, frame)`` — all are checked against
    # the declared return type (issues #94/#95). ``inferred_return_type``
    # is the representative (last) one for display.
    return_frames: list[tuple[int, FrameType]] = field(default_factory=list)
    # Diagnostic suppression spec from a ``# type: ignore`` comment on the
    # function's ``def`` line.  ``None`` suppresses ALL codes; a non-empty
    # frozenset suppresses only the listed codes; the empty frozenset (default)
    # means no suppression.
    suppressed_codes: frozenset[str] | None = frozenset()
    # Row-variable name from a ``@rowpoly("R")`` decorator (C-14), else
    # ``None``. Recorded here for the row-polymorphism threading that later
    # tiers build on; it has no effect on the current verdict.
    row_var: str | None = None
    # Per-parameter row variables from ``@rowpoly(a="R1", b="R2")`` (Tier 5):
    # param name -> row-variable name. Empty for the single-``R`` / no-decorator
    # forms. Surfaced (alongside ``row_var``) in the ``--format json`` function
    # entries so editors can show a helper's bound row variable(s) (Tier 6).
    param_row_vars: dict[str, str] = field(default_factory=dict)
    # Declared ``drops=`` restriction of a positional ``@rowpoly("R", drops=...)``
    # (the selector/regex AST node), else None. Recorded for parity with the
    # signature; consumed by the preservation check and call-site threading.
    rowpoly_drops: ast.expr | None = None

    @property
    def has_errors(self) -> bool:
        """Return True if any errors were found during analysis."""
        return len(self.errors) > 0

    @property
    def has_warnings(self) -> bool:
        """Return True if any warnings were emitted."""
        return len(self.warnings) > 0


def _resolve_declared_type(
    annotation: ast.expr,
    schema_registry: SchemaRegistry,
    with_field_spans: bool = False,
) -> tuple[FrameType | None, str | None]:
    """Resolve a declared FrameType from a Pandera ``DataFrame[Schema]`` annotation.

    Returns ``(frame_type, error)``. Both are ``None`` when the annotation
    doesn't declare a Pandera-backed frame type. ``error`` is reserved for
    future schema-resolution errors; currently always ``None``.

    ``with_field_spans`` carries the schema's declared-field ``column_spans``
    (issue #110) — set ONLY for the declared-RETURN binding, where they are
    the SECONDARY ("declared here") mismatch location. Parameter / local /
    validate bindings leave it ``False`` so an input schema's field spans
    never masquerade as a body-producing PRIMARY span on a pass-through
    column.
    """
    pandera_ft = extract_dataframe_annotation(
        annotation, schema_registry, with_field_spans=with_field_spans
    )
    if pandera_ft is not None:
        return pandera_ft, None
    return None, None


def _annotation_declares_frame(
    annotation: ast.expr,
    schema_registry: SchemaRegistry,
) -> bool:
    """Return True if the annotation is ``DataFrame[Schema]`` / ``LazyFrame[Schema]``."""
    return extract_dataframe_annotation(annotation, schema_registry) is not None


def _schema_definition_error(schema_name: str, schema_registry: SchemaRegistry) -> str | None:
    """pple-broken-schema-annotation message for a schema whose definition provably crashes pandera.

    Issue #69: a wrong-arity ``Annotated[pl.<Dtype>, ...]`` field makes
    pandera raise a deferred TypeError the first time the schema is used
    (``to_schema`` / ``validate`` / ``@pa.check_types``), so every function
    referencing the schema is dead on arrival regardless of what its body
    does. Returns ``None`` for unknown or healthy schemas.
    """
    schema = schema_registry.get(schema_name)
    if schema is None or not schema.definition_errors:
        return None
    details = "; ".join(
        f"field '{field_name}': {detail}" for field_name, detail in schema.definition_errors.items()
    )
    return tag(
        BROKEN_SCHEMA_ANNOTATION,
        f"schema '{schema_name}' cannot be used at runtime: {details}",
    )


def _schema_definition_warning(schema_name: str, schema_registry: SchemaRegistry) -> str | None:
    """pplw-unrecognized-annotation message for a schema with unrecognized field annotations.

    Issue #77: a field annotation polypolarism cannot translate registers
    as a column of Unknown dtype instead of silently vanishing (which
    produced phantom "extra column" FPs on strict schemas and vanished-
    column FNs on open ones). A warning rather than an error: the name may
    be a runtime alias of a real dtype (``MyAlias = pl.Int64`` resolves
    fine in pandera), so the schema is not provably broken — but if it
    does NOT resolve, pandera raises TypeError the first time the schema
    is used. Returns ``None`` for unknown or fully-recognized schemas.
    """
    schema = schema_registry.get(schema_name)
    if schema is None or not schema.definition_warnings:
        return None
    details = "; ".join(
        f"field '{field_name}': {detail}"
        for field_name, detail in schema.definition_warnings.items()
    )
    return tag(
        UNRECOGNIZED_ANNOTATION,
        f"schema '{schema_name}' has unrecognized field annotations: {details} — "
        f"each column is treated as Unknown dtype (pandera raises TypeError at "
        f"first use if the annotation does not resolve to a dtype at runtime)",
    )


class _RemovedApiCheck:
    """pple-removed-api reporting shared by the expression and body analyzers."""

    errors: list[str]
    _reported_removed: set[tuple[int, int, str]]

    def _check_removed_api(self, kind: str, method: str, node: ast.Call) -> bool:
        """pple-removed-api for a method / keyword argument polars 2.0 removed,
        or a method (``ADDED_METHODS``) newer than the target polars version.

        ``kind`` is the receiver kind keying ``REMOVED_2_0_METHODS`` /
        ``REMOVED_2_0_KWARGS`` (``"frame"``, ``"group_by"``, ``"expr"`` or a
        namespace name). Silent under the 1.x profile, where these are only
        deprecated. Returns True when the METHOD itself is removed — the
        caller then stops analyzing the call (one clear error; the result
        degrades) — and False otherwise, including when only a keyword
        argument was flagged (the call's shape is unaffected).
        """
        profile = polars_profile()
        if kind == "group_by":
            call_desc = f"group_by(...).{method}()"
        elif kind in ("frame", "expr"):
            call_desc = f".{method}()"
        else:
            call_desc = f".{kind}.{method}()"
        added = ADDED_METHODS.get((kind, method))
        if added is not None and not getattr(profile, added[0]):
            self._report_removed(
                node,
                method,
                f"`{call_desc}` is not available in polars {profile.name} (added in "
                f"polars {added[1]}) — calling it raises AttributeError at runtime",
                suffix=False,
            )
            return True
        if not profile.removed_2_0_methods:
            return False
        method_hint = REMOVED_2_0_METHODS.get((kind, method))
        if method_hint is not None:
            self._report_removed(
                node, method, f"`{call_desc}` was removed in polars 2.0; {method_hint}"
            )
            return True
        for kw in node.keywords:
            kw_hint = REMOVED_2_0_KWARGS.get((kind, method), {}).get(kw.arg or "")
            if kw_hint is not None:
                self._report_removed(
                    node,
                    f"{method}:{kw.arg}",
                    f"the `{kw.arg}=` argument of `{call_desc}` was removed in polars 2.0; {kw_hint}",
                )
            if kind == "frame" and method == "join" and kw.arg == "how":
                how = _str_constant(kw.value)
                if how in REMOVED_2_0_JOIN_HOW:
                    self._report_removed(
                        node,
                        "join:how",
                        f'`join(how="{how}")` was removed in polars 2.0; {REMOVED_2_0_JOIN_HOW[how]}',
                    )
        return False

    def _report_removed(
        self, node: ast.Call, key: str, message: str, *, suffix: bool = True
    ) -> None:
        dedup = (node.lineno, node.col_offset, key)
        if dedup in self._reported_removed:
            return
        self._reported_removed.add(dedup)
        if suffix:
            message = f"{message} — calling it raises at runtime on polars 2.x"
        self.errors.append(tag(REMOVED_API, message))


class ExpressionAnalyzer(_RemovedApiCheck, ast.NodeVisitor):
    """Analyze expressions to infer their types and output column names."""

    def __init__(
        self,
        current_frame: FrameType,
        warnings: list[str] | None = None,
        registry: FunctionRegistry | None = None,
        element_dtype: DataType | None = None,
        int_consts: Mapping[str, int] | None = None,
        schema_registry: SchemaRegistry | None = None,
        param_relax_info: dict[str, tuple[str, Span]] | None = None,
    ):
        self.current_frame = current_frame
        self.errors: list[str] = []
        # (lineno, col_offset, what) already reported as pple-removed-api.
        self._reported_removed: set[tuple[int, int, str]] = set()
        # Pandera schema registry, passed in by the body analyzer so a pple-undeclared-column
        # island column-not-found can build its quick-fix object (Batch B,
        # Request 2). ``None`` when standalone — the fix is simply omitted.
        self.schema_registry = schema_registry
        # Schema name -> (param_name, annotation Span) for the "relax the
        # param" pple-undeclared-column helper (Batch B, Request 4). ``None`` when standalone.
        self.param_relax_info: dict[str, tuple[str, Span]] = param_relax_info or {}
        # Shared advisory channel (passed in by the body analyzer so warnings
        # bubble up to FunctionAnalysis). New list when used standalone.
        self.warnings: list[str] = warnings if warnings is not None else []
        self.registry = registry or FunctionRegistry()
        # Dtype that ``pl.element()`` resolves to. Set only by the
        # ``list.eval(...)`` body analysis (issue #44), where polars binds
        # the element to the list's inner dtype; ``None`` everywhere else
        # keeps ``pl.element()`` unresolved (silent).
        self.element_dtype = element_dtype
        # Name -> int constant bindings snapshot (function locals shadowing
        # module-level), passed in by the body analyzer (backlog B-5). Feeds
        # ``_const_int`` so int-valued call args (rolling min_samples /
        # window_size / ddof) resolve like literals. Empty when standalone.
        self.int_consts: Mapping[str, int] = int_consts if int_consts is not None else {}
        # True while ``analyze_agg_expr``'s chain fallback re-enters the
        # expression analyser (backlog N-5): expression-level aggregations
        # then infer with the grouped ("agg") context, so the probed
        # grouped-panic cells (e.g. ``product`` on UInt128) are still rejected
        # inside ``agg(...)`` method chains. False everywhere else —
        # ``select``/``with_columns`` are whole-frame reductions.
        self._in_agg_chain = False

    def _const_int(self, node: ast.expr | None) -> int | None:
        """Resolve ``node`` to an int: a literal, or a ``Name`` bound to an
        int constant (mirrors the body analyzer's ``_const_str``)."""
        value = _int_literal(node)
        if value is not None:
            return value
        if isinstance(node, ast.Name):
            return self.int_consts.get(node.id)
        return None

    def analyze_agg_expr(self, node: ast.expr) -> AggExpr | None:
        """Analyze an aggregation expression like pl.col("x").sum().alias("total")."""
        # Pattern: pl.col("col").agg_func().alias("name") or pl.col("col").agg_func()
        alias = None
        agg_node = node

        # Check for .alias("name") at the end
        if isinstance(node, ast.Call):
            if isinstance(node.func, ast.Attribute) and node.func.attr == "alias":
                if (
                    node.args
                    and isinstance(node.args[0], ast.Constant)
                    and isinstance(node.args[0].value, str)
                ):
                    alias = node.args[0].value
                    agg_node = node.func.value

        # Zero-arg ``pl.len()`` / ``pl.count()`` — group-size aggregations
        # that take no input column. polars returns its IDX dtype (UInt32)
        # and defaults the output column name to the function name. Uses
        # the pre-resolved-dtype AggExpr form; the kwarg path in
        # ``_infer_agg_call`` overwrites ``alias`` with the kwarg name.
        if (
            isinstance(agg_node, ast.Call)
            and isinstance(agg_node.func, ast.Attribute)
            and agg_node.func.attr in ("len", "count")
            and isinstance(agg_node.func.value, ast.Name)
            and agg_node.func.value.id == "pl"
            and not agg_node.args
        ):
            return AggExpr(
                column=alias or agg_node.func.attr,
                function=None,
                alias=alias,
                dtype=UInt32(),
            )

        # Now look for the aggregation function call
        if isinstance(agg_node, ast.Call):
            if isinstance(agg_node.func, ast.Attribute):
                agg_func_name = agg_node.func.attr
                col_expr = agg_node.func.value

                agg_func_value = agg_function_for(agg_func_name)
                if agg_func_value is not None:
                    # Form 1: ``pl.col("X").<agg>()`` — receiver is the col.
                    col_name = self._extract_col_name(col_expr)

                    # std/var with an explicit literal ``ddof=0`` flip the
                    # result's nullability (issue #60) — call-level detail
                    # the direct AggExpr form cannot carry. Skip the direct
                    # form so the chain fallback below routes through the
                    # ddof-aware expression path. Form-1 only: in the
                    # ``pl.std("X", 0)`` shorthand the ddof sits at a
                    # different positional slot and stays Nullable (safe
                    # side; the shorthand path lives in _analyze_pl_func).
                    if (
                        col_name is not None
                        and agg_func_name in ("std", "var")
                        and _stdvar_ddof_zero(agg_node)
                    ) or (agg_func_name == "quantile" and _quantile_list_arg(agg_node)):
                        # A list-quantile (issue #170) raises in grouped
                        # context — reported by the expression path.
                        col_name = None
                    elif col_name is None:
                        # Form 2: ``pl.<agg>("X")`` top-level shorthand —
                        # the column name is the first positional arg of
                        # the call, not buried inside a separate
                        # ``pl.col(...)`` receiver.
                        if isinstance(col_expr, ast.Name) and col_expr.id == "pl" and agg_node.args:
                            col_name = _str_constant(agg_node.args[0])

                    if col_name:
                        return AggExpr(
                            column=col_name,
                            function=agg_func_value,
                            alias=alias,
                        )

        # Implicit list aggregation (issue #27): a bare column reference in
        # ``agg`` with no reducing function collects each group's values
        # into a list — ``agg(vs=pl.col("v"))`` is ``List(Int64)`` at
        # runtime, not the element dtype. Single-arg ``pl.col("x")`` only;
        # anything with a method chain was consumed by the branches above
        # or falls through to the chain fallback. A bare string constant is
        # the same thing — polars parses ``agg("v")`` as ``pl.col("v")``.
        if isinstance(agg_node, ast.Call) and len(agg_node.args) == 1 and not agg_node.keywords:
            bare_col = self._extract_col_name(agg_node)
            if bare_col is not None:
                return AggExpr(column=bare_col, function=AggFunction.LIST, alias=alias)
        bare_str = _str_constant(agg_node)
        if bare_str is not None:
            return AggExpr(column=bare_str, function=AggFunction.LIST, alias=alias)

        # Chain fallback: anything more elaborate (post-aggregation method
        # chains like ``pl.col("ts").max().dt.year()``, arithmetic on the
        # aggregated value, sub-namespace methods on the aggregated value,
        # etc.) is handled by reusing the expression analyser. We delegate to
        # ``analyze_select_expr`` on the *original* node (it strips the
        # ``.alias(...)`` itself), and turn its (name, dtype) into an
        # AggExpr with a pre-resolved ``dtype`` override. The flag keeps the
        # grouped ("agg") inference context alive through the re-entry
        # (backlog N-5).
        prev_in_agg = self._in_agg_chain
        self._in_agg_chain = True
        try:
            chain_name, chain_dtype = self.analyze_select_expr(node)
        finally:
            self._in_agg_chain = prev_in_agg
        if chain_dtype is not None:
            # Implicit list aggregation of non-reducing chains (issues #86 /
            # #168): an entry whose top level does not reduce — elementwise
            # arithmetic, ``str.*`` transforms, ``cast``, a terminal UDF
            # (``map_elements`` / ``map_batches`` / ``pl.map_groups``, see
            # ``_udf_list_wraps_in_agg``) — keeps one value per row, so
            # polars wraps each group's values: ``agg(x=pl.col("v") + 1)``
            # is ``List(Int64)`` at runtime. See ``_agg_yields_column``.
            # An Unknown (unmodeled, already loudly degraded) result stays
            # Unknown: the unmodeled call might itself be a reducer.
            if not isinstance(chain_dtype, Unknown) and _agg_yields_column(agg_node):
                chain_dtype = ListT(chain_dtype)
            # Anchor the AggExpr to the deepest pl.col so the column-existence
            # check elsewhere has a sensible source attribution; if there's no
            # bare pl.col (e.g. a literal-driven expression) we fall back to
            # the alias / inferred name.
            anchor_col = self._find_deep_col(node) or chain_name or ""
            return AggExpr(
                column=anchor_col,
                function=None,
                alias=chain_name,
                dtype=chain_dtype,
            )

        return None

    def _find_deep_col(self, node: ast.expr) -> str | None:
        """Walk down a method chain to find the innermost ``pl.col("X")`` reference."""
        if isinstance(node, ast.Call):
            direct = self._extract_col_name(node)
            if direct is not None:
                return direct
            if isinstance(node.func, ast.Attribute):
                return self._find_deep_col(node.func.value)
        if isinstance(node, ast.Attribute):
            return self._find_deep_col(node.value)
        if isinstance(node, ast.BinOp):
            return self._find_deep_col(node.left) or self._find_deep_col(node.right)
        return None

    def _extract_col_name(self, node: ast.expr) -> str | None:
        """Extract column name from pl.col("name") expression."""
        if isinstance(node, ast.Call):
            if isinstance(node.func, ast.Attribute):
                if node.func.attr == "col":
                    if isinstance(node.func.value, ast.Name) and node.func.value.id == "pl":
                        if (
                            node.args
                            and isinstance(node.args[0], ast.Constant)
                            and isinstance(node.args[0].value, str)
                        ):
                            return node.args[0].value
        return None

    # Methods on a column expression that always produce Boolean.
    # ``not_`` is deliberately absent (issue #72): it negates Booleans but
    # operates BITWISE on integers — see ``_NOT_VALID_RECEIVERS`` below.
    _BOOLEAN_PREDICATE_METHODS = frozenset(
        {
            "is_null",
            "is_not_null",
            "is_nan",
            "is_not_nan",
            "is_finite",
            "is_infinite",
            "is_unique",
            "is_duplicated",
            "is_first_distinct",
            "is_last_distinct",
            "is_in",
            "is_between",
            "has_nulls",
        }
    )

    # ---- bitwise/logical NOT (issue #72) -------------------------------------
    # Probed (polars 1.41.2) receiver matrix for ``Expr.not_`` / ``~``. The
    # integer behaviour is documented contract — the ``Expr.not_`` docstring
    # says it "operates bitwise on integers":
    # - Boolean -> Boolean (null-preserving: ~null is null);
    # - every int width (Int8..Int128, UInt8..UInt128) -> same dtype
    #   (bitwise NOT: ~1 == -2, ~UInt8(1) == 254) — i.e. every valid
    #   receiver is dtype-preserving;
    # - everything else (floats incl. Float16, Utf8, Binary, Date,
    #   Datetime, Time, Duration, Decimal, Categorical, Enum, List, Array,
    #   Struct, Null) raises InvalidOperationError
    #   ("dtype `X` not supported in 'not' operation") -> pple-non-numeric-operand and the
    #   output degrades to Unknown.
    _NOT_VALID_RECEIVERS = (
        Boolean,
        Int8,
        Int16,
        Int32,
        Int64,
        Int128,
        UInt8,
        UInt16,
        UInt32,
        UInt64,
        UInt128,
    )

    # Receivers ``-expr`` (unary minus / ``ast.USub``) is dtype-preserving on
    # (issue #136, probed 1.41.2): signed ints, floats, Duration, Decimal.
    # Unsigned ints, Boolean and Date/Datetime/Time raise InvalidOperationError.
    _NEG_VALID_RECEIVERS = (
        Int8,
        Int16,
        Int32,
        Int64,
        Int128,
        Float16,
        Float32,
        Float64,
        Duration,
        Decimal,
    )

    # Methods that return Float64 from any numeric receiver.
    _FLOAT_RETURN_METHODS = frozenset(
        {
            "log",
            "log10",
            "log1p",
            "exp",
            "sqrt",
            "cbrt",
            "entropy",
        }
    )

    # Methods that preserve the receiver's dtype (numeric mostly).
    _DTYPE_PRESERVING_METHODS = frozenset(
        {
            "abs",
            "round",
            "clip",
            "floor",
            "ceil",
            "sign",
            "neg",
            "shrink_dtype",
            "rechunk",
            # Window methods are absent: ``over``'s dtype depends on
            # ``mapping_strategy`` (issues #32/#45), the cum_* family is
            # strictly typed (``_CUM_INVALID_RECEIVERS`` below, issue #49),
            # and rolling_sum/min/max are strictly typed AND windowed-
            # nullable (``_ROLLING_INVALID_RECEIVERS`` below, issue #57).
            "set_sorted",
            "reverse",
        }
    )

    # ---- cumulative reducers (issue #49) ------------------------------------
    # Probed (polars 1.41.2) receiver-dtype matrix for the cum_* family.
    # Receivers listed here raise InvalidOperationError at runtime
    # ("'cum_sum' operation not supported for dtype 'str'") -> pple-non-numeric-operand and
    # the output degrades to Unknown. ``cum_count`` is deliberately absent:
    # it returns UInt32 for EVERY receiver dtype (probed incl. String /
    # List / Struct / Null) and keeps its own branch. The Float64-returning
    # rolling family (rolling_mean & co.) is NOT mirrored here — polars
    # accepts e.g. rolling_mean on String (all-null Float64, probed), so it
    # stays in the silent path; rolling_sum/min/max ARE strictly typed —
    # see ``_ROLLING_INVALID_RECEIVERS`` below (issue #57).
    # Array receivers probed too (issue #53): cum_sum/cum_prod/cum_min/
    # cum_max all raise "operation not supported for dtype array[...]";
    # cum_count is fine (UInt32 for every receiver, Array included).
    _CUM_INVALID_RECEIVERS: dict[str, tuple[type[DataType], ...]] = {
        "cum_sum": (Utf8, Date, Datetime, Time, ListT, Array, Struct, Categorical, Enum, Null),
        "cum_prod": (
            Utf8,
            Date,
            Datetime,
            Time,
            Duration,
            Decimal,
            ListT,
            Array,
            Struct,
            Categorical,
            Enum,
            Null,
        ),
        # Binary probed on 1.44.2 (InvalidOperationError).
        "cum_min": (Utf8, Binary, ListT, Array, Struct, Null),
        "cum_max": (Utf8, Binary, ListT, Array, Struct, Null),
    }
    # polars 2.x (probed 2.1.0): cum_min / cum_max accept String and Binary.
    _CUM_INVALID_RECEIVERS_2X: dict[str, tuple[type[DataType], ...]] = {
        **_CUM_INVALID_RECEIVERS,
        "cum_min": (ListT, Array, Struct, Null),
        "cum_max": (ListT, Array, Struct, Null),
    }

    # Probed-valid non-preserving cells. cum_sum upcasts narrow ints to
    # Int64 as an overflow guard (matches the polars docs); Boolean sums
    # to UInt32 and Decimal widens its precision to 38 (scale kept).
    _CUM_SUM_INT64_RECEIVERS = (Int8, Int16, UInt8, UInt16)
    # cum_prod computes in Int64 for every int dtype narrower than UInt64
    # (UInt64 / Int128 / UInt128 keep their dtype); Boolean also -> Int64.
    _CUM_PROD_INT64_RECEIVERS = (Int8, Int16, Int32, Int64, UInt8, UInt16, UInt32, Boolean)

    # ---- dtype-carrying rolling reducers (issue #57; deferred from #49) -----
    # Probed (polars 1.41.2) receiver-dtype matrix for rolling_sum/min/max.
    # Receivers listed here raise InvalidOperationError at runtime ->
    # pple-non-numeric-operand and the output degrades to Unknown. rolling_min/max accept
    # Boolean and the temporals (dtype-preserving); rolling_sum rejects
    # them all except Boolean (-> UInt32).
    _ROLLING_INVALID_RECEIVERS: dict[str, tuple[type[DataType], ...]] = {
        "rolling_sum": (
            Utf8,
            Date,
            Datetime,
            Time,
            Duration,
            Decimal,
            ListT,
            Array,
            Struct,
            Categorical,
            Enum,
            Null,
        ),
        "rolling_min": (Utf8, Decimal, ListT, Array, Struct, Categorical, Enum, Null),
        "rolling_max": (Utf8, Decimal, ListT, Array, Struct, Categorical, Enum, Null),
    }

    # Probed-valid non-preserving cells: rolling_sum upcasts narrow ints to
    # Int64 (overflow guard, mirrors cum_sum) and Boolean to UInt32; every
    # other accepted receiver keeps its dtype (incl. Int128/UInt128).
    _ROLLING_SUM_INT64_RECEIVERS = (Int8, Int16, UInt8, UInt16)

    # ---- numeric-only elementwise methods (issue #62) -----------------------
    # Probed (polars 1.41.2) receiver-dtype matrix for the numeric-ish
    # members of ``_DTYPE_PRESERVING_METHODS``. Receivers listed here raise
    # InvalidOperationError at runtime (e.g. "rounding ('half_to_even') can
    # only be used on numeric types") -> pple-non-numeric-operand and the output degrades to
    # Unknown. Deliberately unlisted:
    # - round/floor/ceil on Decimal(p, s) -> Decimal(p, s) (preserving;
    #   floor/ceil are NOT float-only and are int-identity);
    # - abs/neg on Duration and Decimal -> preserving;
    # - clip accepts everything physically numeric — temporals, Decimal,
    #   Categorical and Enum included (probed with numeric AND with
    #   matching-dtype literal bounds; bare strings bounds are column refs).
    #   Bound-dtype interactions are out of scope: only receivers that
    #   reject every bound are flagged;
    # - sign on floats keeps the float dtype in 1.41.2 (no Int8 cast);
    # - shrink_dtype: deprecated no-op in 1.41.2, accepts every dtype.
    _NON_NUMERIC_DTYPES = (
        Utf8,
        Binary,
        Boolean,
        Date,
        Datetime,
        Time,
        Duration,
        Categorical,
        Enum,
        ListT,
        Array,
        Struct,
        Null,
    )
    _ELEMENTWISE_INVALID_RECEIVERS: dict[str, tuple[type[DataType], ...]] = {
        "round": _NON_NUMERIC_DTYPES,
        "floor": _NON_NUMERIC_DTYPES,
        "ceil": _NON_NUMERIC_DTYPES,
        "clip": (Utf8, Binary, Boolean, ListT, Array, Struct, Null),
        "abs": (
            Utf8,
            Binary,
            Boolean,
            Date,
            Datetime,
            Time,
            Categorical,
            Enum,
            ListT,
            Array,
            Struct,
            Null,
        ),
        "sign": _NON_NUMERIC_DTYPES,
        # neg additionally rejects EVERY unsigned int and Int128
        # ("`neg` operation not supported for dtype `u128`" / `i128`).
        "neg": (
            Utf8,
            Binary,
            Boolean,
            Date,
            Datetime,
            Time,
            Categorical,
            Enum,
            ListT,
            Array,
            Struct,
            Null,
            UInt8,
            UInt16,
            UInt32,
            UInt64,
            UInt128,
            Int128,
        ),
    }

    # Probed matrix for ``_FLOAT_RETURN_METHODS`` (issue #62). The error
    # class varies per cell (InvalidOperationError / ComputeError / rust
    # panic) -> pple-non-numeric-operand and the output degrades to Unknown. Deliberately
    # unlisted: String, Boolean, the temporals, Decimal and Null are
    # ACCEPTED by every member except entropy (polars casts them into
    # Float64 non-strictly; String yields all-null Float64) and must stay
    # silent; log1p/exp also accept Categorical/Enum. interpolate and
    # ewm_mean (issue #62 report) accept String too — both stay on the
    # silent/unhandled path.
    _FLOAT_RETURN_INVALID_RECEIVERS: dict[str, tuple[type[DataType], ...]] = {
        "log": (Binary, Categorical, Enum, ListT, Array, Struct),
        "log10": (Binary, Categorical, Enum, ListT, Array, Struct),
        "log1p": (Binary, ListT, Array, Struct),
        "exp": (Binary, ListT, Array, Struct),
        "sqrt": (Binary, Categorical, Enum, ListT, Array, Struct),
        "cbrt": (Binary, Categorical, Enum, ListT, Array, Struct),
        # entropy is the aggregating member: it rejects String/Boolean/
        # Null too, yet accepts temporals/Decimal/Categorical/Enum.
        "entropy": (Utf8, Binary, Boolean, ListT, Array, Struct, Null),
    }
    # polars 2.x matrix (probed 2.1.0): log / log10 / log1p / exp stopped
    # casting non-numeric receivers into Float64, and entropy rejects the
    # temporals and Categorical / Enum but now accepts Boolean. sqrt / cbrt
    # are unchanged.
    _FLOAT_RETURN_INVALID_RECEIVERS_2X: dict[str, tuple[type[DataType], ...]] = {
        **_FLOAT_RETURN_INVALID_RECEIVERS,
        **{
            method: (Utf8, Binary, Date, Datetime, Duration, Time, Categorical, Enum)
            + (ListT, Array, Struct, Null)
            for method in ("log", "log10", "log1p", "exp")
        },
        "entropy": (Utf8, Binary, Date, Datetime, Duration, Time, Categorical, Enum)
        + (ListT, Array, Struct, Null),
    }

    # Shift-like methods: receiver dtype, but head positions become NULL.
    # ``pct_change`` is deliberately absent (issue #71): it divides, so it
    # is NOT dtype-preserving — see ``_PCT_CHANGE_INVALID_RECEIVERS``.
    _SHIFT_LIKE_METHODS = frozenset({"shift", "diff"})

    # ---- pct_change (issue #71) ----------------------------------------------
    # Probed (polars 1.41.2) receiver matrix. ``pct_change`` divides by the
    # most-recent non-null element (same family as ``/``-division, issue
    # #14): float receivers keep their width (Float16 -> Float16,
    # Float32 -> Float32); every other accepted receiver — ints at all
    # widths (Int128/UInt128 included), Boolean, Date / Datetime (any
    # unit/tz) / Time / Duration, Decimal and Null — is cast to Float64
    # first, and Utf8 is accepted via polars' non-strict cast (all-null
    # Float64). Receivers listed here raise at runtime
    # (InvalidOperationError / ComputeError: "casting from X to Float64
    # not supported") — except Struct, which ABORTS the process in rust
    # (probed SIGSEGV, not a catchable error) — so the cell is flagged all
    # the same -> pple-non-numeric-operand and the output degrades to Unknown.
    _PCT_CHANGE_INVALID_RECEIVERS = (Binary, Categorical, Enum, ListT, Array, Struct)

    # ---- over(mapping_strategy="join") cardinality classification ----------
    # Probed (polars 1.41.2; issue #45): "join" only gathers the windowed
    # expression into a List when it is multi-valued per group. A
    # scalar-per-group expression (aggregation — arithmetic on one
    # included, e.g. ``sum() + 1``) broadcasts WITHOUT a List wrapper
    # under every strategy. Methods that reduce a group to one value:
    _OVER_SCALAR_METHODS = frozenset(
        {
            "sum",
            "mean",
            "count",
            "len",
            "n_unique",
            "first",
            "last",
            "min",
            "max",
            "std",
            "var",
            "median",
            "quantile",
            "product",
            "implode",
            "entropy",
        }
    )

    # Length-changing but multi-valued-per-group methods: their output is
    # not a broadcastable scalar, so "join" gathers it into a List
    # (probed: ``head(1)`` / ``unique()`` / ``drop_nulls()`` -> List).
    _OVER_VECTOR_METHODS = frozenset(
        {
            "head",
            "tail",
            "limit",
            "slice",
            "sample",
            "gather",
            "gather_every",
            "unique",
            "filter",
            "drop_nulls",
            "drop_nans",
            "sort",
            "sort_by",
            "top_k",
            "bottom_k",
            "explode",
            "flatten",
        }
    )

    # Methods whose output cardinality is decided by an opaque callable.
    _OVER_OPAQUE_CARDINALITY_METHODS = frozenset({"map_batches", "pipe"})

    # Rolling reductions to Float64.
    _ROLLING_FLOAT_METHODS = frozenset(
        {
            "rolling_mean",
            "rolling_std",
            "rolling_var",
            "rolling_median",
            "rolling_quantile",
        }
    )

    # ---- sub-namespace return type tables ----------------------------------
    # All six tables are re-exports from compat.polars_api so the polars
    # surface knowledge stays in one place.

    _STR_RETURN = STR_NAMESPACE_RETURN
    _DT_RETURN = DT_NAMESPACE_RETURN
    _DT_PRESERVING = DT_NAMESPACE_PRESERVING
    _LIST_PRESERVING = LIST_NAMESPACE_PRESERVING

    # Per-method receiver validity for the ``.dt`` namespace (issue #139),
    # probed on polars 1.41.2: each method maps to the temporal receiver
    # classes it is INVALID on (a runtime InvalidOperationError / SchemaError).
    # Calendar accessors + date/timestamp/epoch + truncate/round/offset_by/
    # month_* need Date/Datetime; time-of-day needs Datetime/Time; total_* needs
    # Duration. ``replace/convert_time_zone`` (Datetime-only at runtime) stay out
    # of this map: a non-Datetime receiver keeps the deliberate legacy leniency
    # (issue #50 tz surface). Methods absent from the map (e.g. to_string/
    # strftime, which are format-dependent) are also unrestricted.
    _DT_INVALID_RECEIVERS: dict[str, tuple[type[DataType], ...]] = {
        **{
            m: (Time, Duration)
            for m in (
                "year",
                "iso_year",
                "month",
                "day",
                "weekday",
                "quarter",
                "week",
                "ordinal_day",
                "date",
                "timestamp",
                "epoch",
                "truncate",
                "round",
                "offset_by",
                "month_start",
                "month_end",
            )
        },
        **{
            m: (Date, Duration)
            for m in ("hour", "minute", "second", "millisecond", "microsecond", "nanosecond")
        },
        **{
            m: (Date, Datetime, Time)
            for m in (
                "total_days",
                "total_hours",
                "total_minutes",
                "total_seconds",
                "total_milliseconds",
                "total_microseconds",
                "total_nanoseconds",
            )
        },
    }
    _LIST_ELEMENT_RETURN = LIST_NAMESPACE_ELEMENT_RETURN
    _BIN_RETURN = BIN_NAMESPACE_RETURN
    _CAT_RETURN = CAT_NAMESPACE_RETURN

    def analyze_select_expr(self, node: ast.expr) -> tuple[str | None, DataType | None]:
        """Analyze a select expression, return (output_name, type)."""
        # Check for .alias() wrapper
        alias = None
        inner_node = node

        if isinstance(node, ast.Call):
            if isinstance(node.func, ast.Attribute) and node.func.attr == "alias":
                if (
                    node.args
                    and isinstance(node.args[0], ast.Constant)
                    and isinstance(node.args[0].value, str)
                ):
                    alias = node.args[0].value
                    inner_node = node.func.value

        # Bare Python constants are literal columns (``df.select(x=1)`` is
        # ``pl.lit(1).alias("x")`` in polars). Bare *positional* strings in
        # select/with_columns are column names — but those are consumed by
        # the callers (``_str_constant``) before this method ever sees them.
        # ``infer_lit`` checks bool before int (bool subclasses int).
        if isinstance(inner_node, ast.Constant) and (
            inner_node.value is None or isinstance(inner_node.value, (bool, int, float, str, bytes))
        ):
            return alias, infer_lit(inner_node.value)

        # Comparison expressions (==, !=, <, <=, >, >=) -> Boolean.
        # A Nullable operand makes the result Nullable (``null > 0`` is null).
        # Probed-invalid dtype pairs flag pple-incompatible-operands (issue #33) — each adjacent
        # pair of a chained comparison is checked. The result stays Boolean:
        # the dtype is not in question, the error is the signal.
        if isinstance(inner_node, ast.Compare):
            operand_types = [self.analyze_select_expr(inner_node.left)[1]]
            for cmp in inner_node.comparators:
                operand_types.append(self.analyze_select_expr(cmp)[1])
            for op, left_type, right_type in zip(
                inner_node.ops, operand_types, operand_types[1:], strict=False
            ):
                op_sym = _CMP_OP_SYMBOLS.get(type(op))
                if op_sym is None or left_type is None or right_type is None:
                    continue
                left_inner = left_type.inner if isinstance(left_type, Nullable) else left_type
                right_inner = right_type.inner if isinstance(right_type, Nullable) else right_type
                if _comparison_invalid(left_inner, right_inner):
                    self.errors.append(
                        tag(
                            INCOMPATIBLE_OPERANDS,
                            f"comparison '{left_inner} {op_sym} {right_inner}' is not "
                            f"supported — polars rejects comparing these dtypes at "
                            f"runtime; cast an operand first",
                        )
                    )
            resolved = [t for t in operand_types if t is not None]
            return alias, _wrap_nullable_if_any(Boolean(), resolved)

        # Bitwise a & b, a | b, a ^ b. On Boolean operands these are logical
        # operators -> Boolean; on INTEGER operands polars performs real
        # bitwise arithmetic and returns the integer promotion result (issue
        # #137: ``i8 & i16`` -> Int16, same-dtype -> same dtype). Nullability
        # propagates from either operand (``null & true`` is null).
        if isinstance(inner_node, ast.BinOp) and isinstance(
            inner_node.op, (ast.BitAnd, ast.BitOr, ast.BitXor)
        ):
            _, left_type = self.analyze_select_expr(inner_node.left)
            _, right_type = self.analyze_select_expr(inner_node.right)
            resolved = [t for t in (left_type, right_type) if t is not None]
            left_inner = left_type.inner if isinstance(left_type, Nullable) else left_type
            right_inner = right_type.inner if isinstance(right_type, Nullable) else right_type
            result: DataType = Boolean()
            if (
                polars_profile().strict_bool_int_logic
                and left_inner is not None
                and right_inner is not None
                and {_arith_category(left_inner), _arith_category(right_inner)} == {"bool", "num"}
                and type(left_inner if not isinstance(left_inner, Boolean) else right_inner)
                in INTEGER_DTYPES
            ):
                # Probed 2.1.0: Boolean x integer logic raises ComputeError
                # (1.x computed bitwise on the integer promotion).
                self.errors.append(
                    tag(
                        INCOMPATIBLE_OPERANDS,
                        f"bitwise/logical operation between {left_inner} and "
                        f"{right_inner} is not supported on polars 2.x — polars "
                        f"raises ComputeError at runtime; cast the integer to "
                        f"Boolean (or the Boolean to an integer) first",
                    )
                )
                return alias, None
            if (
                left_inner is not None
                and right_inner is not None
                and type(left_inner) in INTEGER_DTYPES
                and type(right_inner) in INTEGER_DTYPES
            ):
                promoted = supertype(left_inner, right_inner)
                if promoted is not None:
                    result = promoted
            return alias, _wrap_nullable_if_any(result, resolved)

        # ``~expr`` negates Booleans but operates BITWISE on integers,
        # preserving the dtype (issue #72) — same matrix as ``Expr.not_``;
        # see ``_NOT_VALID_RECEIVERS``. ``~null`` is null, so nullability
        # carries through.
        if isinstance(inner_node, ast.UnaryOp) and isinstance(inner_node.op, ast.Invert):
            _, operand_type = self.analyze_select_expr(inner_node.operand)
            return alias, self._not_dtype(operand_type, op_desc="~")

        # ``-expr`` (unary minus): dtype-preserving for signed ints / floats /
        # Duration / Decimal; unsigned ints and Boolean (and Date/Datetime/
        # Time) raise InvalidOperationError at runtime -> pple-non-numeric-operand
        # (issue #136). ``-null`` is null, so nullability carries through.
        if isinstance(inner_node, ast.UnaryOp) and isinstance(inner_node.op, ast.USub):
            _, operand_type = self.analyze_select_expr(inner_node.operand)
            return alias, self._neg_dtype(operand_type)

        # Python ``not expr`` -> Boolean. On a polars Expr it raises
        # TypeError at expression-construction time (``Expr.__bool__`` is
        # ambiguous), so this only ever reaches a frame for plain Python
        # truthiness — which IS a bool.
        if isinstance(inner_node, ast.UnaryOp) and isinstance(inner_node.op, ast.Not):
            _, operand_type = self.analyze_select_expr(inner_node.operand)
            resolved = [operand_type] if operand_type is not None else []
            return alias, _wrap_nullable_if_any(Boolean(), resolved)

        # Arithmetic binary operations like pl.col("x") * 2. Both operands
        # are resolved (keeping the missing-column error side-effects) and
        # classified three ways (issue #30): allowed -> result dtype,
        # known-invalid -> pple-incompatible-operands + Unknown output, otherwise the legacy
        # promote-or-keep-left fallback.
        if isinstance(inner_node, ast.BinOp):
            left_name, left_type = self.analyze_select_expr(inner_node.left)
            _, right_type = self.analyze_select_expr(inner_node.right)
            output_name = alias if alias else left_name
            resolved = [t for t in (left_type, right_type) if t is not None]

            if left_type is not None and right_type is not None:
                left_inner = left_type.inner if isinstance(left_type, Nullable) else left_type
                right_inner = right_type.inner if isinstance(right_type, Nullable) else right_type
                # Literal-operand fitting (issue #147): a bare numeric literal
                # adopts the COLUMN operand's dtype (minimal widening if it does
                # not fit), rather than promoting as a uniform Int64/Float64.
                # Only when exactly one side is a literal.
                left_lit = _arith_literal_value(inner_node.left)
                right_lit = _arith_literal_value(inner_node.right)
                if right_lit is not None and left_lit is None:
                    left_inner, right_inner = _fit_literal_operands(
                        left_inner, right_inner, right_lit
                    )
                elif left_lit is not None and right_lit is None:
                    right_inner, left_inner = _fit_literal_operands(
                        right_inner, left_inner, left_lit
                    )
                # Null literals keep promote_types' Null -> Nullable[T]
                # rules — except next to a Decimal, where polars widens the
                # precision even against an all-null literal (probed:
                # Decimal(10,2) + None -> all-null Decimal(38,2)), so the
                # Decimal arm owns those cells (issue #52).
                struct_result = self._struct_arith_2x(
                    inner_node, left_type, right_type, left_lit, right_lit
                )
                if struct_result is not None:
                    return output_name, struct_result or None
                has_null = isinstance(left_type, Null) or isinstance(right_type, Null)
                has_decimal = isinstance(left_inner, Decimal) or isinstance(right_inner, Decimal)
                if not has_null or has_decimal:
                    verdict = _arith_verdict(inner_node.op, left_inner, right_inner)
                    if verdict is _ARITH_INVALID:
                        op_sym = _OP_SYMBOLS.get(type(inner_node.op), "?")
                        self.errors.append(
                            tag(
                                INCOMPATIBLE_OPERANDS,
                                f"arithmetic '{left_inner} {op_sym} {right_inner}' is not "
                                f"supported — polars raises InvalidOperationError at "
                                f"runtime; cast an operand first",
                            )
                        )
                        # The error is the signal; don't fabricate a dtype —
                        # the named output registers as Unknown downstream.
                        return output_name, None
                    if isinstance(verdict, DataType):
                        return output_name, _wrap_nullable_if_any(verdict, resolved)
                    # verdict is None — operand outside the understood set;
                    # fall through to the legacy behaviour below.

            if isinstance(inner_node.op, ast.Div):
                # polars true division always yields Float64, even for
                # int/int (issue #14) — ``//`` is the dtype-preserving one.
                if any(_base_is_unknown(t) for t in resolved):
                    return output_name, Unknown()
                if resolved:
                    return output_name, _wrap_nullable_if_any(Float64(), resolved)
                # Neither operand resolved — fall through so the output is
                # registered as Unknown downstream.
            elif left_type is not None and right_type is not None:
                try:
                    return output_name, promote_types(left_type, right_type)
                except TypePromotionError:
                    # Arithmetic outside the understood set (Decimal,
                    # List, exotic ints, ...): keep the left operand's
                    # dtype, but nullability from either side still
                    # propagates.
                    return output_name, _wrap_nullable_if_any(left_type, resolved)
            elif resolved:
                # Only one operand resolved — use its type (the historical
                # take-left behaviour, generalised to either side).
                return output_name, resolved[0]

        # Method-chain on a column expression (is_null, fill_null, std, abs, ...)
        chain_result = self._analyze_method_chain(inner_node)
        if chain_result is not None:
            chain_name, chain_type = chain_result
            output_name = alias if alias else chain_name
            return output_name, chain_type

        # Top-level pl.<func>(...) constructors (pl.struct / concat_str / format / coalesce)
        pl_result = self._analyze_pl_func(inner_node)
        if pl_result is not None:
            pl_name, pl_type = pl_result
            output_name = alias if alias else pl_name
            return output_name, pl_type

        # Check for pl.col("name")
        col_name = self._extract_col_name(inner_node)
        if col_name:
            try:
                col_type = infer_col(col_name, self.current_frame)
                output_name = alias if alias else col_name
                return output_name, col_type
            except ColumnNotFoundError as e:
                self.errors.append(
                    _column_not_found_tagged(e, self.schema_registry, self.param_relax_info)
                )
                return None, None

        # Check for pl.lit(value)
        lit_type = self._extract_lit_type(inner_node)
        if lit_type:
            return alias, lit_type

        # Unrecognised expression — surface the alias (if any) so a trailing
        # ``.alias("x")`` still names an Unknown-typed output column.
        return alias, None

    def _analyze_pl_func(self, node: ast.expr) -> tuple[str | None, DataType] | None:
        """Recognise ``pl.struct(...)`` / ``pl.concat_str(...)`` / ``pl.format(...)`` /
        ``pl.coalesce(...)`` top-level constructor calls."""
        if not isinstance(node, ast.Call):
            return None
        if not isinstance(node.func, ast.Attribute):
            return None
        if not (isinstance(node.func.value, ast.Name) and node.func.value.id == "pl"):
            return None
        name = node.func.attr

        # Zero-arg ``pl.len()`` — row count, polars' IDX dtype (UInt32).
        # The default output column name is "len".
        if name == "len" and not node.args:
            return "len", UInt32()

        # ``pl.element()`` — the per-element placeholder inside
        # ``list.eval(...)`` bodies (issue #44). Resolves to the bound
        # element dtype when this analyzer was spun up for an eval body;
        # outside eval it stays unresolved (polars errors at runtime, but
        # flagging that is out of scope — silence avoids false positives).
        if name == "element" and not node.args and self.element_dtype is not None:
            return None, self.element_dtype

        # A list/tuple literal mixed with further positional args does NOT
        # flatten at runtime (issue #59) — flag it and degrade to Unknown
        # instead of typing the flatten that never happens.
        if name in _MULTI_EXPR_HELPERS and _mixed_list_args(node.args):
            self.errors.append(
                tag(
                    LIST_LITERAL_MISUSE,
                    f"pl.{name}: a list literal mixed with other positional "
                    f"arguments is not flattened — polars raises TypeError "
                    f"(or misparses the list as a nested literal) at runtime; "
                    f"pass either varargs or one single list",
                )
            )
            return None, Unknown()

        if name == "concat_str":
            # Under the default ``ignore_nulls=False`` a null in ANY operand
            # nulls the whole result, so the output is nullable iff an operand
            # is nullable (issue #138). ``ignore_nulls=True`` drops nulls before
            # joining, so the result stays non-null. Each operand is resolved
            # (a bare string is a column ref) to read its nullability and keep
            # the column-not-found validation.
            any_nullable = False
            for arg in _flatten_expr_args(node.args):
                _, arg_type = self._resolve_expr_or_col_str(arg)
                if isinstance(arg_type, (Nullable, Null)):
                    any_nullable = True
            ignore_nulls = any(
                kw.arg == "ignore_nulls"
                and isinstance(kw.value, ast.Constant)
                and kw.value.value is True
                for kw in node.keywords
            )
            return None, Nullable(Utf8()) if (any_nullable and not ignore_nulls) else Utf8()

        if name == "format":
            for arg in _flatten_expr_args(node.args):
                self._validate_subexpr(arg)
            return None, Utf8()

        if name == "struct":
            fields: dict[str, DataType] = {}
            for arg in _flatten_expr_args(node.args):
                # In expression-input position a bare string is a column
                # reference: ``pl.struct(["a", "b"])`` ≡
                # ``pl.struct(pl.col("a"), pl.col("b"))``.
                col = _str_constant(arg)
                if col is None:
                    col = self._extract_col_name(arg)
                if col is None:
                    continue
                try:
                    fields[col] = infer_col(col, self.current_frame)
                except ColumnNotFoundError as e:
                    self.errors.append(
                        _column_not_found_tagged(e, self.schema_registry, self.param_relax_info)
                    )
            # Keyword args name the fields: ``pl.struct(x=expr)`` → field
            # ``x`` (issue #47). The value can be any expression; an
            # un-inferable one keeps the field as Unknown rather than
            # dropping it (issue #8 philosophy).
            for kw in node.keywords:
                if kw.arg is None:
                    continue
                _, kw_dtype = self.analyze_select_expr(kw.value)
                fields[kw.arg] = kw_dtype if kw_dtype is not None else Unknown()
            return None, Struct(fields)

        # ``pl.map_groups(exprs, function, return_dtype=...)`` — a UDF over
        # the input expressions (issue #86). The output column takes the
        # first input expression's name (probed, polars 1.41.2/1.37.0).
        # With ``return_dtype=`` (third positional or kwarg) the result
        # dtype is the declared one; the implicit list-aggregation wrap in
        # agg context (and its ``returns_scalar=True`` exemption) is applied
        # by ``analyze_agg_expr``. Without it, polypolarism falls back to
        # the first input column's dtype and warns (pplw-missing-return-dtype), mirroring
        # map_elements / map_batches.
        if name == "map_groups":
            exprs_node: ast.expr | None = node.args[0] if node.args else None
            declared_node: ast.expr | None = node.args[2] if len(node.args) >= 3 else None
            for kw in node.keywords:
                if kw.arg == "exprs":
                    exprs_node = kw.value
                elif kw.arg == "return_dtype":
                    declared_node = kw.value
            first_col: str | None = None
            if exprs_node is not None:
                elems = _flatten_expr_args([exprs_node])
                if elems:
                    first_col = self._extract_col_name(elems[0]) or _str_constant(elems[0])
            declared = _resolve_pl_dtype(declared_node) if declared_node is not None else None
            if declared is not None:
                return first_col, declared
            map_groups_fallback: DataType = Unknown()
            if first_col is not None:
                try:
                    map_groups_fallback = infer_col(first_col, self.current_frame)
                except ColumnNotFoundError as e:
                    self.errors.append(
                        _column_not_found_tagged(e, self.schema_registry, self.param_relax_info)
                    )
            self.warnings.append(
                tag(
                    MISSING_RETURN_DTYPE,
                    "map_groups: no `return_dtype=` was supplied, so polypolarism "
                    "falls back to the first input column's dtype. Add e.g. "
                    "`return_dtype=pl.Float64` to make the result type precise.",
                )
            )
            return first_col, map_groups_fallback

        # ``pl.<agg>("col")`` top-level shorthand — equivalent to
        # ``pl.col("col").<agg>()``. Recognised in ``select`` /
        # ``with_columns`` so the column survives downstream lookups.
        agg_func = _pl_agg_shorthand(name)
        if agg_func is not None and node.args:
            col = _str_constant(node.args[0])
            if col is not None:
                try:
                    col_type = infer_col(col, self.current_frame)
                except ColumnNotFoundError as e:
                    self.errors.append(
                        _column_not_found_tagged(e, self.schema_registry, self.param_relax_info)
                    )
                    return col, None  # type: ignore[return-value]
                try:
                    result_type = infer_agg_result_type(
                        agg_func,
                        col_type,
                        context="agg" if self._in_agg_chain else "select",
                    )
                except GroupByTypeError as e:
                    self.errors.append(tag(GROUPBY, str(e)))
                    return col, None  # type: ignore[return-value]
                if self._in_agg_chain and grouped_agg_always_null(agg_func, col_type):
                    self.warnings.append(_all_null_agg_warning(agg_func, col_type))
                return col, result_type

        if name == "coalesce":
            args = _flatten_expr_args(node.args)
            inferred: list[DataType] = []
            any_non_nullable = False
            for arg in args:
                _, t = self._resolve_expr_or_col_str(arg)
                if t is None:
                    continue
                inferred.append(t)
                if not isinstance(t, Nullable):
                    any_non_nullable = True
            if not inferred:
                return None, None  # type: ignore[return-value]
            unified: DataType = inferred[0]
            for t in inferred[1:]:
                try:
                    unified = unify_types(unified, t)
                except TypeUnificationError:
                    return None, unified
            # If any operand is non-Nullable, the coalesced result is non-Nullable.
            if any_non_nullable and isinstance(unified, Nullable):
                unified = unified.inner
            # Preserve the first-element column name as the default output
            # name (a bare string element names the output like pl.col does).
            first_name = None
            if args:
                first_name = self._extract_col_name(args[0]) or _str_constant(args[0])
            return first_name, unified

        if name == "concat_list":
            elem_types: list[DataType] = []
            for arg in _flatten_expr_args(node.args):
                _, t = self._resolve_expr_or_col_str(arg)
                if t is not None:
                    elem_types.append(t)
            if not elem_types:
                return None, ListT(Unknown())
            elem: DataType = elem_types[0]
            for t in elem_types[1:]:
                try:
                    elem = unify_types(elem, t)
                except TypeUnificationError:
                    elem = Unknown()
                    break
            return None, ListT(elem)

        if name in ("sum_horizontal", "min_horizontal", "max_horizontal", "mean_horizontal"):
            operands: list[DataType] = []
            for arg in _flatten_expr_args(node.args):
                _, t = self._resolve_expr_or_col_str(arg)
                if t is not None:
                    operands.append(t)
            if not operands:
                return None, Unknown()
            # Horizontal ops skip nulls: the result is null only when every
            # input is null, so the result is Nullable only if *all* resolved
            # operands are. Strip per-operand wrappers before promotion.
            all_nullable = all(isinstance(t, Nullable) for t in operands)
            inners = [t.inner if isinstance(t, Nullable) else t for t in operands]
            result: DataType
            if name == "mean_horizontal":
                # Probed (polars 1.41.2; backlog N-4): Float32 iff every
                # operand is Float32; any other operand widens to Float64.
                result = Float32() if all(isinstance(t, Float32) for t in inners) else Float64()
            else:
                result = inners[0]
                for t in inners[1:]:
                    try:
                        result = promote_types(result, t)
                    except TypePromotionError:
                        result = Unknown()
                        break
            if all_nullable and not isinstance(result, Unknown):
                result = Nullable(result)
            return None, result

        # Range constructors (issue #140): probed 1.41.2. ``int_range`` -> Int64
        # (or an explicit literal ``dtype=``); ``int_ranges`` -> List of that;
        # ``datetime_ranges`` -> List(Datetime[us]) — the plurals of the already
        # modeled ``pl.datetime_range``.
        if name in ("int_range", "int_ranges"):
            range_dtype: DataType = Int64()
            for kw in node.keywords:
                if kw.arg == "dtype":
                    resolved_dtype = _resolve_pl_dtype(kw.value)
                    if resolved_dtype is not None:
                        range_dtype = resolved_dtype
            return None, ListT(range_dtype) if name == "int_ranges" else range_dtype

        if name == "datetime_ranges":
            return None, ListT(Datetime())

        # Any other ``pl.<fn>(...)`` expression constructor is unmodeled: loud-
        # degrade to Unknown with a warning, symmetric with an unmodeled method
        # (issue #140), rather than the old silent hard-fail. ``pl.col`` /
        # ``pl.lit`` are handled by the caller after this returns None.
        if name not in ("col", "lit"):
            self.warnings.append(_unmodeled_method_warning(f"pl.{name}()"))
            return None, Unknown()

        return None

    def _resolve_expr_or_col_str(self, node: ast.expr) -> tuple[str | None, DataType | None]:
        """Resolve one element of a multi-expression helper's arguments.

        polars treats a bare string in expression-input position as a column
        reference (``pl.coalesce(["a", "b"])`` ≡
        ``pl.coalesce(pl.col("a"), pl.col("b"))``), so strings resolve via
        the frame — with pple-column-not-found on closed frames, mirroring the ``pl.col``
        path. Everything else goes through ``analyze_select_expr``.
        """
        s = _str_constant(node)
        if s is not None:
            try:
                return s, infer_col(s, self.current_frame)
            except ColumnNotFoundError as e:
                self.errors.append(
                    _column_not_found_tagged(e, self.schema_registry, self.param_relax_info)
                )
                return s, None
        return self.analyze_select_expr(node)

    def _eval_body_dtype(
        self, element_dtype: DataType, call_node: ast.Call | None
    ) -> DataType | None:
        """Type-check a ``list.eval`` / ``arr.eval`` body (issue #44 / #53).

        Runs the body through a child analyzer with ``pl.element()`` bound
        to the container's element dtype; the child's errors (e.g. pple-incompatible-operands
        from Int+String arithmetic) bubble up. Returns the body dtype, or
        ``None`` when it cannot be resolved.
        """
        if call_node is None or not call_node.args:
            return None
        child = ExpressionAnalyzer(
            self.current_frame,
            warnings=self.warnings,
            registry=self.registry,
            element_dtype=element_dtype,
            int_consts=self.int_consts,
            schema_registry=self.schema_registry,
            param_relax_info=self.param_relax_info,
        )
        _, body_dtype = child.analyze_select_expr(call_node.args[0])
        self.errors.extend(child.errors)
        return body_dtype

    def _container_agg_result(
        self, namespace: str, method: str, receiver_inner: ListT | Array
    ) -> DataType | None:
        """Verdict for a ``list.<agg>()`` / ``arr.<agg>()`` reduction (issue #55).

        Probed-invalid cells flag pple-non-numeric-operand — the runtime error class varies
        per cell (InvalidOperationError / ComputeError / rust panic) — and
        degrade the output to Unknown. Unclaimed cells return ``None``
        (silent Unknown downstream). The element's own Nullable wrapper
        does not change the verdict.
        """
        element = receiver_inner.inner
        if isinstance(element, Nullable):
            element = element.inner
        verdict = container_agg_return(namespace, method, element)
        if isinstance(verdict, ContainerAggInvalid):
            self.errors.append(
                tag(
                    NON_NUMERIC_OPERAND,
                    f"{namespace}.{method}: operation not supported for dtype "
                    f"{receiver_inner} — polars raises an error at runtime",
                )
            )
            return Unknown()
        # An empty sub-list aggregates to null for the reducing aggregations
        # (min/max/mean/median/std/var), and ``List(T)`` always admits empty
        # sub-lists, so the result is unconditionally nullable (issue #130).
        # ``sum`` (empty -> 0) and ``len`` stay non-null; fixed-width ``arr``
        # sub-lists are never empty, so only the ``list`` namespace wraps.
        if (
            namespace == "list"
            and method in _LIST_AGG_EMPTY_NULLABLE
            and isinstance(verdict, DataType)
            and not isinstance(verdict, (Nullable, Unknown))
        ):
            return Nullable(verdict)
        return verdict

    @staticmethod
    def _null_on_oob_true(call_node: ast.Call | None) -> bool:
        """True if a ``list/arr.get(...)`` call passes literal ``null_on_oob=True``.

        Default (``False``) raises on out-of-bounds; ``True`` maps OOB to null.
        A non-literal keyword is treated as the default (only claim nullable
        when provable) — see issue #128.
        """
        if call_node is None:
            return False
        for kw in call_node.keywords:
            if kw.arg == "null_on_oob":
                return isinstance(kw.value, ast.Constant) and kw.value.value is True
        return False

    def _element_return_is_nullable(
        self, namespace: str, method: str, call_node: ast.Call | None
    ) -> bool:
        """Whether a list/arr element accessor can yield null (issue #128).

        ``list.first`` / ``list.last`` always can — ``List(T)`` admits empty
        sub-lists, which produce a null element (probed polars 1.41.2). ``get``
        can when ``null_on_oob=True`` is passed (the default raises on OOB
        instead). Fixed-width ``arr.first`` / ``arr.last`` never yield null
        (probed), so only ``arr.get(null_on_oob=True)`` does.
        """
        if method in ("first", "last"):
            return namespace == "list"
        if method == "get":
            return self._null_on_oob_true(call_node)
        return False

    def _dispatch_namespace_method(
        self,
        namespace: str,
        method: str,
        receiver_type: DataType | None,
        call_node: ast.Call | None = None,
    ) -> DataType | None:
        """Resolve ``<col_expr>.<namespace>.<method>(...)`` to a DataType.

        ``receiver_type`` is the dtype of the column the namespace was attached
        to (``None`` if it couldn't be resolved). The receiver's nullability
        is preserved on the result for almost all of these methods.

        ``call_node`` is the full ``ast.Call`` (e.g. ``...struct.field("x")``);
        passed in so per-namespace handlers that need arguments
        (``struct.field`` / ``struct.rename_fields``, ``list.eval``,
        ``str.to_datetime``, ``dt.replace_time_zone`` /
        ``dt.convert_time_zone``) can read them.
        """
        receiver_inner = receiver_type
        receiver_is_nullable = False
        if isinstance(receiver_type, Nullable):
            receiver_inner = receiver_type.inner
            receiver_is_nullable = True

        result: DataType | None = None

        if namespace == "bin":
            result = self._BIN_RETURN.get(method)
            if result is None and polars_profile().bin_find:
                result = BIN_NAMESPACE_RETURN_2_2.get(method)
        elif namespace == "str":
            if method == "from_code_point":
                # Integer receiver -> String (polars 2.2.0); the receiver
                # gate in ``_analyze_method_chain`` already checked the dtype.
                result = Utf8() if polars_profile().str_from_code_point else None
            elif method == "to_datetime":
                # The output tz depends on the arguments (issue #50
                # collateral): default naive, ``time_zone=`` literal sets
                # the tz, a format literal containing ``%z`` is probed to
                # yield Datetime[UTC]. Unknowable arguments -> Unknown.
                result = _str_to_datetime_dtype(call_node)
            elif method == "to_decimal":
                # The scale comes from the (required, keyword-only)
                # ``scale=`` argument (issue #61) — Decimal(38, scale) for
                # an int literal, Unknown otherwise.
                result = _str_to_decimal_dtype(call_node)
            else:
                result = self._STR_RETURN.get(method)
            # ``str.to_integer`` / ``str.to_datetime`` / ``str.to_date`` /
            # ``str.to_time`` accept ``strict=False``, which maps every
            # unparseable string to null. The String source is always
            # value-dependent, so a literal ``strict=False`` makes the result
            # Nullable (issues #129/#151, siblings of #125); ``strict=True`` /
            # default keeps the current non-null result.
            if (
                method in ("to_integer", "to_datetime", "to_date", "to_time")
                and result is not None
                and not isinstance(result, (Nullable, Unknown))
                and call_node is not None
                and _has_strict_false_kw(call_node)
            ):
                result = Nullable(result)
        elif namespace == "dt":
            invalid_dt = (
                method in self._DT_INVALID_RECEIVERS
                and receiver_inner is not None
                and isinstance(receiver_inner, self._DT_INVALID_RECEIVERS[method])
            )
            if invalid_dt:
                # Per-method receiver mismatch (issue #139): the runtime raises
                # InvalidOperationError / SchemaError. Flag it and degrade the
                # output to Unknown.
                invalid_types = self._DT_INVALID_RECEIVERS[method]
                valid_names = ", ".join(
                    t.__name__ for t in (Date, Datetime, Time, Duration) if t not in invalid_types
                )
                self.errors.append(
                    tag(
                        WRONG_NAMESPACE_DTYPE,
                        f"dt.{method}: not supported for a {receiver_inner} column — "
                        f"polars raises at runtime; dt.{method} requires {valid_names}",
                    )
                )
                result = Unknown()
            elif method in ("replace_time_zone", "convert_time_zone") and isinstance(
                receiver_inner, Datetime
            ):
                # These SET the tz — blanket receiver-preservation would
                # claim the old tz and manufacture false positives now
                # that tz mismatches are flagged (issue #50 collateral).
                # The receiver's time unit is preserved (issue #66).
                result = _time_zone_arg_dtype(method, call_node, receiver_inner)
                # ``replace_time_zone`` injects nulls under the DST policies
                # ``ambiguous="null"`` / ``non_existent="null"`` (issue #152),
                # value-dependent like ``cast(strict=False)``.
                if (
                    method == "replace_time_zone"
                    and result is not None
                    and not isinstance(result, (Nullable, Unknown))
                    and call_node is not None
                    and _tz_injects_null(call_node)
                ):
                    result = Nullable(result)
            elif method == "epoch":
                # Argument-dependent (issue #73): "d" -> Int32, the
                # sub-second units -> Int64 — dispatched before the fixed
                # table below.
                result = _dt_epoch_dtype(call_node)
            elif method in self._DT_RETURN:
                result = self._DT_RETURN[method]
            elif method in self._DT_PRESERVING and receiver_inner is not None:
                result = receiver_inner
        elif namespace == "list":
            if method == "len":
                result = UInt32()
            elif method == "eval" and isinstance(receiver_inner, ListT):
                # ``list.eval(body)`` runs ``body`` element-wise with
                # ``pl.element()`` bound to the list's inner dtype
                # (issue #44). A child analyzer type-checks the body —
                # its errors (e.g. pple-incompatible-operands from Int+String arithmetic)
                # bubble up — and the result is List(body dtype);
                # an unresolvable body degrades to List(Unknown).
                body_dtype = self._eval_body_dtype(receiver_inner.inner, call_node)
                result = ListT(body_dtype if body_dtype is not None else Unknown())
            elif method in self._LIST_PRESERVING and receiver_inner is not None:
                result = receiver_inner
            elif isinstance(receiver_inner, ListT):
                if method in self._LIST_ELEMENT_RETURN:
                    result = receiver_inner.inner
                    if self._element_return_is_nullable(
                        "list", method, call_node
                    ) and not isinstance(result, (Nullable, Unknown)):
                        # An empty / too-short sub-list yields null (issue #128).
                        result = Nullable(result)
                elif method in CONTAINER_AGG_METHODS:
                    result = self._container_agg_result("list", method, receiver_inner)
        elif namespace == "arr":
            # Issue #53: the polars arr namespace mirrors most of the list
            # namespace but is dispatched separately — several methods
            # de-array into a List, and the receiver must be Array.
            if method in ARR_NAMESPACE_RETURN:
                result = ARR_NAMESPACE_RETURN[method]
            elif method == "eval" and isinstance(receiver_inner, Array):
                # ``arr.eval(body)`` runs ``body`` element-wise like
                # ``list.eval`` — the body is type-checked with
                # ``pl.element()`` bound to the element dtype and its
                # errors bubble up. Probed (polars 1.41.2): the default
                # keeps the Array container; ``as_list=True`` (keyword-
                # only, added in polars 1.41 — issue #53) yields
                # ``List(body dtype)`` instead, for dtype-changing,
                # aggregating AND length-changing bodies alike (probe:
                # ``arr.eval(pl.element().filter(...), as_list=True)``
                # -> List(Int64)). A non-literal ``as_list`` leaves the
                # container kind unknowable -> Unknown.
                body_dtype = self._eval_body_dtype(receiver_inner.inner, call_node)
                element = body_dtype if body_dtype is not None else Unknown()
                as_list_node = (
                    next((kw.value for kw in call_node.keywords if kw.arg == "as_list"), None)
                    if call_node is not None
                    else None
                )
                if as_list_node is None:
                    result = Array(element, receiver_inner.width)
                elif isinstance(as_list_node, ast.Constant) and isinstance(
                    as_list_node.value, bool
                ):
                    result = (
                        ListT(element)
                        if as_list_node.value
                        else Array(element, receiver_inner.width)
                    )
                else:
                    result = Unknown()
            elif method in ARR_NAMESPACE_PRESERVING and receiver_inner is not None:
                result = receiver_inner
            elif isinstance(receiver_inner, Array):
                element = receiver_inner.inner
                if method in ARR_NAMESPACE_ELEMENT_RETURN:
                    result = element
                    if self._element_return_is_nullable(
                        "arr", method, call_node
                    ) and not isinstance(result, (Nullable, Unknown)):
                        # arr.get(null_on_oob=True) yields null out of bounds
                        # (issue #128); fixed-width first/last never do.
                        result = Nullable(result)
                elif method in ARR_NAMESPACE_TO_LIST:
                    result = ListT(element)
                elif method in CONTAINER_AGG_METHODS:
                    result = self._container_agg_result("arr", method, receiver_inner)
        elif namespace == "cat":
            # Issue #54. ``get_categories`` returns the category list (one
            # row per category): length-changing, and its output carries no
            # nulls even for a nullable receiver (probed) — skip the
            # receiver-nullability wrap.
            result = self._CAT_RETURN.get(method)
            if method == "get_categories":
                return result
        elif namespace == "struct":
            if method == "field" and call_node is not None and call_node.args:
                field_name = _str_constant(call_node.args[0])
                if field_name is not None and isinstance(receiver_inner, Struct):
                    field_dtype = receiver_inner.fields.get(field_name)
                    if field_dtype is None:
                        if receiver_inner.open:
                            # OPEN struct (backlog C-9): the field may
                            # exist among the unknown ones — ADR-0006
                            # assumption semantics.
                            field_dtype = Unknown()
                        else:
                            self.errors.append(
                                tag(
                                    COLUMN_NOT_FOUND,
                                    f"struct.field: '{field_name}' not found in "
                                    f"{receiver_inner}. Available fields: "
                                    f"{list(receiver_inner.fields.keys())}",
                                )
                            )
                            return None
                    result = field_dtype
            elif method == "rename_fields":
                # Probed (polars 1.41.2; issue #48): the new names are
                # applied positionally to the existing fields. On polars
                # 1.x length mismatches do NOT raise — fewer names truncate the struct
                # to the renamed prefix, surplus names are ignored — exactly
                # ``zip`` semantics. Non-literal names or an unresolved
                # receiver degrade to Unknown: keeping the original field
                # names was issue #48's false positive.
                new_names: list[str] | None = None
                if call_node is not None and call_node.args:
                    new_names = _str_list_or_tuple(call_node.args[0])
                if (
                    new_names is not None
                    and isinstance(receiver_inner, Struct)
                    and not receiver_inner.open
                ):
                    n_fields = len(receiver_inner.fields)
                    if polars_profile().rename_fields_exact_count and len(new_names) != n_fields:
                        # polars 2.x raises SchemaError instead of zipping
                        # (probed 2.1.0, both fewer and surplus names).
                        self.errors.append(
                            tag(
                                WRONG_NAMESPACE_DTYPE,
                                f"struct.rename_fields: {len(new_names)} name(s) "
                                f"for a struct with {n_fields} field(s) "
                                f"({receiver_inner}) — polars 2.x raises "
                                f"SchemaError at runtime; pass exactly one name per "
                                f"field (drop fields first with `struct.field(...)` / "
                                f"`pl.struct(...)`)",
                            )
                        )
                        # One clear error; the column degrades silently.
                        return Unknown()
                    # strict=False: zip-truncation IS the probed 1.x semantics.
                    result = Struct(
                        dict(zip(new_names, receiver_inner.fields.values(), strict=False))
                    )
                else:
                    result = Unknown()

        if result is None:
            return None
        if receiver_is_nullable and not isinstance(result, (Nullable, Unknown)):
            return Nullable(result)
        return result

    def _struct_arith_2x(
        self,
        node: ast.BinOp,
        left_type: DataType,
        right_type: DataType,
        left_lit: int | float | None,
        right_lit: int | float | None,
    ) -> DataType | Literal[False] | None:
        """Struct x non-struct arithmetic on polars 2.x (probed 2.1.0).

        Each field resolves its own result with the other operand, exactly
        like a column of the field's dtype would (literal fitting included:
        a Float32 field + 1.5 stays Float32); any non-numeric field raises
        InvalidOperationError. Returns ``None`` when the rule does not apply
        (1.x profile, no closed Struct operand, Struct x Struct), ``False``
        after reporting an error, else the result dtype.
        """
        if not polars_profile().struct_arith_per_field:
            return None
        left_inner = left_type.inner if isinstance(left_type, Nullable) else left_type
        right_inner = right_type.inner if isinstance(right_type, Nullable) else right_type
        struct_left = isinstance(left_inner, Struct)
        if struct_left == isinstance(right_inner, Struct):
            return None
        struct, other = (left_inner, right_inner) if struct_left else (right_inner, left_inner)
        assert isinstance(struct, Struct)
        if struct.open:
            return None
        literal = right_lit if struct_left else left_lit
        fields: dict[str, DataType] = {}
        for name, field_type in struct.fields.items():
            field_inner = field_type.inner if isinstance(field_type, Nullable) else field_type
            if _arith_category(field_inner) not in ("num", "bool") and not isinstance(
                field_inner, Decimal
            ):
                if isinstance(field_inner, Unknown):
                    fields[name] = Unknown()
                    continue
                op_sym = _OP_SYMBOLS.get(type(node.op), "?")
                self.errors.append(
                    tag(
                        INCOMPATIBLE_OPERANDS,
                        f"cannot {op_sym} a struct with non-numeric field "
                        f"'{name}' ({field_inner}) on polars 2.x — polars raises "
                        f"InvalidOperationError at runtime; apply the arithmetic "
                        f"to the numeric fields with `struct.with_fields(...)`",
                    )
                )
                return False
            field_operand, other_operand = field_inner, other
            if literal is not None:
                field_operand, other_operand = _fit_literal_operands(field_inner, other, literal)
            verdict = (
                _arith_verdict(node.op, field_operand, other_operand)
                if struct_left
                else _arith_verdict(node.op, other_operand, field_operand)
            )
            if isinstance(verdict, DataType):
                fields[name] = _wrap_nullable_if_any(verdict, [field_type])
            else:
                fields[name] = Unknown()
        return _wrap_nullable_if_any(Struct(fields), [left_type, right_type])

    def _decimal_rounding_2x(
        self, method: str, receiver_type: DataType, node: ast.Call
    ) -> DataType:
        """``round`` / ``floor`` / ``ceil`` result on polars 2.x (probed 2.1.0).

        A Decimal receiver gains one digit of precision (capped at 38) when
        the operation can carry into a new integer digit: ``round(n)`` with
        ``n`` below the scale, ``floor`` / ``ceil`` with a non-zero scale.
        Every other receiver keeps its dtype; an unreadable ``decimals``
        degrades a Decimal result to Unknown.
        """
        nullable = isinstance(receiver_type, Nullable)
        inner = receiver_type.inner if nullable else receiver_type
        if not isinstance(inner, Decimal):
            return receiver_type
        if method == "round":
            decimals_node = node.args[0] if node.args else None
            for kw in node.keywords:
                if kw.arg == "decimals":
                    decimals_node = kw.value
            decimals = 0 if decimals_node is None else self._const_int(decimals_node)
            if decimals is None:
                return Unknown()
            widens = decimals < inner.scale
        else:
            widens = inner.scale > 0
        if not widens:
            return receiver_type
        result: DataType = Decimal(min(38, inner.precision + 1), inner.scale)
        return Nullable(result) if nullable else result

    def _not_dtype(self, receiver_type: DataType | None, *, op_desc: str) -> DataType | None:
        """Result dtype of ``~expr`` / ``Expr.not_()`` (issue #72).

        Every valid receiver (Boolean + all integer widths, see
        ``_NOT_VALID_RECEIVERS``) is dtype-preserving — the receiver
        instance is returned so Nullable wrappers (and any future
        parameters) flow through. Invalid receivers are a guaranteed
        runtime InvalidOperationError -> pple-non-numeric-operand and the output degrades
        to Unknown; Unknown / unresolved receivers stay silent.
        """
        if receiver_type is None:
            return None
        inner = receiver_type.inner if isinstance(receiver_type, Nullable) else receiver_type
        if isinstance(inner, Unknown):
            return receiver_type
        if isinstance(inner, self._NOT_VALID_RECEIVERS):
            return receiver_type
        self.errors.append(
            tag(
                NON_NUMERIC_OPERAND,
                f"{op_desc}: operation not supported for dtype {inner} — "
                f"polars raises InvalidOperationError at runtime",
            )
        )
        return None

    def _neg_dtype(self, receiver_type: DataType | None) -> DataType | None:
        """Result dtype of ``-expr`` (unary minus / ``ast.USub``) — issue #136.

        Dtype-preserving for signed ints / floats / Duration / Decimal (see
        ``_NEG_VALID_RECEIVERS``); the Nullable wrapper flows through. Unsigned
        ints, Boolean and Date/Datetime/Time raise InvalidOperationError at
        runtime -> pple-non-numeric-operand. Unknown / unresolved stay silent.
        """
        if receiver_type is None:
            return None
        inner = receiver_type.inner if isinstance(receiver_type, Nullable) else receiver_type
        if isinstance(inner, Unknown):
            return receiver_type
        if isinstance(inner, self._NEG_VALID_RECEIVERS):
            return receiver_type
        self.errors.append(
            tag(
                NON_NUMERIC_OPERAND,
                f"unary '-': operation not supported for dtype {inner} — "
                f"polars raises InvalidOperationError at runtime",
            )
        )
        return None

    def _validate_subexpr(self, node: ast.expr) -> None:
        """Run a sub-expression through analyze_select_expr to surface column errors.

        We discard the type/name; the only side-effect of interest is appending
        to ``self.errors`` when ``pl.col("missing")`` shows up.
        """
        self.analyze_select_expr(node)

    def _check_over_key(self, node: ast.expr) -> None:
        """Validate one ``over`` partition / order key (issue #32).

        A string constant is a column name — checked through ``infer_col``
        so a missing column is pple-column-not-found on a closed frame and silently
        ``Unknown`` on an open one. List/tuple literals are checked
        elementwise. Anything else (``pl.col(...)`` chains etc.) is walked
        through the expression analyzer for its error side effects; the
        ExpressionAnalyzer has no constant environment, so a non-literal
        name stays silent (no false positives).
        """
        s = _str_constant(node)
        if s is not None:
            try:
                infer_col(s, self.current_frame)
            except ColumnNotFoundError as e:
                self.errors.append(
                    _column_not_found_tagged(e, self.schema_registry, self.param_relax_info)
                )
            return
        if isinstance(node, (ast.List, ast.Tuple)):
            for elt in node.elts:
                self._check_over_key(elt)
            return
        self._validate_subexpr(node)

    def _over_receiver_cardinality(self, node: ast.expr) -> str:
        """Per-group cardinality of a windowed expression (issue #45).

        Returns ``"scalar"`` (one value per group — ``over`` broadcasts it
        under every mapping strategy), ``"vector"`` (length-preserving or
        multi-valued — ``mapping_strategy="join"`` gathers it into a List
        per row), or ``"unknown"`` (never guess; the caller degrades the
        dtype to Unknown). Probed against polars 1.41.2 — see
        ``_OVER_SCALAR_METHODS`` / ``_OVER_VECTOR_METHODS``.
        """
        # Bare literal: broadcastable scalar.
        if isinstance(node, ast.Constant):
            return "scalar"
        # Elementwise operators preserve cardinality; an expression is
        # vector as soon as one operand is (``col - col.mean()`` is
        # elementwise even though one side aggregates — probed).
        if isinstance(node, ast.UnaryOp):
            return self._over_receiver_cardinality(node.operand)
        if isinstance(node, (ast.BinOp, ast.Compare)):
            if isinstance(node, ast.BinOp):
                parts = [node.left, node.right]
            else:
                parts = [node.left, *node.comparators]
            kinds = {self._over_receiver_cardinality(part) for part in parts}
            if "unknown" in kinds:
                return "unknown"
            return "vector" if "vector" in kinds else "scalar"
        # Sub-namespace accessor (``.str`` / ``.dt`` / ...): the namespace
        # methods are elementwise — cardinality comes from the receiver.
        if isinstance(node, ast.Attribute) and node.attr in _NAMESPACE_VALID_DTYPES:
            return self._over_receiver_cardinality(node.value)
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
            func = node.func
            if isinstance(func.value, ast.Name) and func.value.id == "pl":
                if func.attr in ("col", "nth", "element"):
                    return "vector"
                if func.attr == "lit":
                    return "scalar"
                # ``pl.sum("a")`` shorthands and zero-arg ``pl.len()`` /
                # ``pl.count()`` reduce the group to one value (probed).
                if func.attr in ("len", "count") or func.attr in AGG_SHORTHAND_NAMES:
                    return "scalar"
                # ``pl.when(...)`` roots and anything else: branch values
                # decide the cardinality — not inspected here.
                return "unknown"
            method = canonicalize_method(func.attr)
            if method in self._OVER_SCALAR_METHODS:
                return "scalar"
            if method in self._OVER_VECTOR_METHODS:
                return "vector"
            if method in self._OVER_OPAQUE_CARDINALITY_METHODS:
                return "unknown"
            # Every other recognised expression method is elementwise —
            # cardinality passes through to its own receiver. (A chain
            # containing a method dtype inference does not understand
            # already resolves to a None dtype, so a misjudged tail here
            # cannot fabricate a dtype.)
            return self._over_receiver_cardinality(func.value)
        return "unknown"

    def _is_in_element_dtype(self, arg: ast.expr) -> DataType | None:
        """Element dtype of an ``is_in`` argument, or ``None`` when not understood.

        - list/tuple/set literal of constants → ``infer_lit`` per element,
          folded with ``unify_types`` (``[1, None]`` → ``Nullable[Int64]``;
          the caller unwraps). Empty, non-constant or non-unifiable → ``None``.
        - any other expression → its inferred dtype; a ``List(T)`` or
          ``Array(T)`` expr contributes ``T`` (both probed), and a
          non-container expr of dtype ``T`` is imploded by polars so it
          contributes ``T`` as well (probed).
        - a bare scalar constant is outside the understood surface → ``None``.
        """
        if isinstance(arg, (ast.List, ast.Tuple, ast.Set)):
            unified: DataType | None = None
            for elt in arg.elts:
                if not isinstance(elt, ast.Constant):
                    return None
                value = elt.value
                if value is not None and not isinstance(value, (bool, int, float, str)):
                    return None
                element = infer_lit(value)
                if unified is None:
                    unified = element
                    continue
                try:
                    unified = unify_types(unified, element)
                except TypeUnificationError:
                    return None
            return unified
        if isinstance(arg, ast.Constant):
            return None
        _, arg_dtype = self.analyze_select_expr(arg)
        if arg_dtype is None:
            return None
        inner = arg_dtype.inner if isinstance(arg_dtype, Nullable) else arg_dtype
        if isinstance(inner, (ListT, Array)):
            return inner.inner
        return inner

    @staticmethod
    def _parse_when_chain(
        node: ast.expr,
    ) -> tuple[list[ast.Call], list[ast.expr], ast.expr | None] | None:
        """Parse a ``pl.when(c1).then(v1)[.when(c2).then(v2)...][.otherwise(v)]``
        chain into ``(when_calls, then_values, otherwise_value)``.

        Returns ``None`` when ``node`` is not such a chain (the walk must
        terminate at a ``pl.when(...)`` root). ``when_calls`` / ``then_values``
        are in source order; ``otherwise_value`` is ``None`` for the
        no-otherwise form.
        """
        otherwise_node: ast.expr | None = None
        cur: ast.expr = node
        if (
            isinstance(cur, ast.Call)
            and isinstance(cur.func, ast.Attribute)
            and cur.func.attr == "otherwise"
        ):
            if len(cur.args) != 1 or cur.keywords:
                return None
            otherwise_node = cur.args[0]
            cur = cur.func.value

        when_calls: list[ast.Call] = []
        then_nodes: list[ast.expr] = []
        while True:
            if not (
                isinstance(cur, ast.Call)
                and isinstance(cur.func, ast.Attribute)
                and cur.func.attr == "then"
            ):
                return None
            if len(cur.args) != 1 or cur.keywords:
                return None
            then_nodes.append(cur.args[0])
            cur = cur.func.value
            if not (
                isinstance(cur, ast.Call)
                and isinstance(cur.func, ast.Attribute)
                and cur.func.attr == "when"
            ):
                return None
            when_calls.append(cur)
            base = cur.func.value
            if isinstance(base, ast.Name) and base.id == "pl":
                break
            cur = base

        # The walk above went outside-in; restore source order.
        when_calls.reverse()
        then_nodes.reverse()
        return when_calls, then_nodes, otherwise_node

    def _analyze_when_chain(self, node: ast.expr) -> tuple[str | None, DataType | None] | None:
        """Type a ``pl.when(...).then(...)[...].otherwise(...)`` chain
        (issues #37/#40).

        Probed (polars 1.41.2):
          - a non-Boolean condition raises ``SchemaError: expected Boolean``
            -> pple-non-boolean-predicate, same gap class as ``filter`` (#28). Bare strings in
            ``when(...)`` are column references; kwargs are equality
            constraints (boolean by construction).
          - the result dtype is the common supertype of every then-value
            plus the otherwise value (``then(pl.lit(1)).otherwise(pl.lit("x"))``
            -> String); strings in then/otherwise are *column references*.
          - a null condition row takes the otherwise branch
            (``[True, None, False]`` -> ``[10, 20, 20]``, null_count 0), so a
            Nullable condition does NOT make the result nullable.
          - without ``.otherwise(...)`` the unmatched rows are null
            (``[10, None, None]``) -> the result is Nullable.

        Returns ``None`` when ``node`` is not a when-chain, ``(None, None)``
        when it is one but a branch (or the supertype fold) is unresolved —
        the caller keeps today's Unknown registration. The default output
        name (polars' ``literal`` / first-branch column name) is deliberately
        not modelled; kwarg/alias naming works as before.
        """
        parsed = self._parse_when_chain(node)
        if parsed is None:
            return None
        when_calls, then_nodes, otherwise_node = parsed

        # Conditions: every positional predicate must be Boolean (issue #37).
        for when_call in when_calls:
            for arg in when_call.args:
                _, cond_dtype = self._resolve_expr_or_col_str(arg)
                cond_error = _nonboolean_predicate_error(cond_dtype, op="when", noun="condition")
                if cond_error is not None:
                    self.errors.append(cond_error)
            for kw in when_call.keywords:
                self._validate_subexpr(kw.value)

        # Branches: fold the supertype over all then-values + otherwise
        # (issue #40). Every branch is walked even after one fails to
        # resolve, so missing-column references keep surfacing pple-column-not-found.
        branch_nodes = list(then_nodes)
        if otherwise_node is not None:
            branch_nodes.append(otherwise_node)
        branch_types: list[DataType] = []
        unresolved = False
        for branch in branch_nodes:
            _, branch_dtype = self._resolve_expr_or_col_str(branch)
            if branch_dtype is None:
                unresolved = True
            else:
                branch_types.append(branch_dtype)
        if unresolved or not branch_types:
            return None, None

        folded: DataType = branch_types[0]
        for branch_dtype in branch_types[1:]:
            merged = supertype(folded, branch_dtype)
            if merged is None:
                # No polars supertype — the runtime error is out of scope
                # here; keep the silent Unknown registration.
                return None, None
            folded = merged
        if _base_is_unknown(folded):
            return None, Unknown()
        if otherwise_node is None and not isinstance(folded, (Nullable, Null)):
            folded = Nullable(folded)
        return None, folded

    def _shift_fill_dtype(self, receiver_type: DataType, fill_node: ast.expr) -> DataType | None:
        """Result dtype of ``shift(n, fill_value=<fill_node>)`` (issue #43).

        Returns ``None`` when the fill is a null literal (``fill_value=None``
        / ``pl.lit(None)``) — probed to behave exactly like no fill, so the
        caller falls back to the Nullable wrap. Bare constants and
        ``pl.lit(<const>)`` take the probed literal-leniency rules; any other
        expression resolves through the analyzer and follows the supertype
        matrix (see ``infer_shift_fill``). An unresolved fill keeps the
        receiver dtype: the slots are filled with *something*, so no
        Nullable wrap, and claiming any other dtype would be a guess.
        """
        # A numeric literal fill_value fits the receiver like a binary operand
        # (issue #156): fold a unary sign (``fill_value=-1`` is Int8-fittable,
        # not Int64) and widen when it does not fit (``fill_value=1000`` ->
        # Int16). Shift preserves the receiver's own nullability (the fill only
        # plugs the shifted-in slots, adding no nulls).
        receiver_inner = (
            receiver_type.inner if isinstance(receiver_type, Nullable) else receiver_type
        )
        fitted = _literal_fill_result(receiver_inner, fill_node)
        if fitted is not None:
            return Nullable(fitted) if isinstance(receiver_type, Nullable) else fitted

        lit_dtype: DataType | None = None
        if isinstance(fill_node, ast.Constant) and (
            fill_node.value is None or isinstance(fill_node.value, (bool, int, float, str))
        ):
            lit_dtype = infer_lit(fill_node.value)
        else:
            lit_dtype = self._extract_lit_type(fill_node)

        if lit_dtype is not None:
            if isinstance(lit_dtype, Null):
                return None
            return infer_shift_fill(receiver_type, lit_dtype, fill_is_literal=True)

        _, fill_dtype = self.analyze_select_expr(fill_node)
        if fill_dtype is None:
            inner, nullable = (
                (receiver_type.inner, True)
                if isinstance(receiver_type, Nullable)
                else (receiver_type, False)
            )
            return Nullable(inner) if nullable else inner
        if isinstance(fill_dtype, Null):
            return None
        return infer_shift_fill(receiver_type, fill_dtype, fill_is_literal=False)

    def _resolve_fill_value_dtype(self, fill_node: ast.expr) -> DataType | None:
        """Dtype of a ``fill_null(value=<fill_node>)`` argument (issues #124/#158).

        Drives both the result dtype (supertype of receiver and fill) and its
        nullability (a null survives only where both sides are null, i.e. iff
        the fill is itself ``Nullable`` / ``Null``). A bare constant uses literal
        inference; ``pl.lit(...)`` and expressions resolve through the analyzer.
        ``None`` when the fill can't be resolved — the caller then keeps the
        receiver dtype rather than guessing.
        """
        if isinstance(fill_node, ast.Constant) and (
            fill_node.value is None or isinstance(fill_node.value, (bool, int, float, str))
        ):
            return infer_lit(fill_node.value)
        lit_dtype = self._extract_lit_type(fill_node)
        if lit_dtype is not None:
            return lit_dtype
        _, fill_dtype = self.analyze_select_expr(fill_node)
        return fill_dtype

    def _analyze_name_method(
        self, method: str, inner_expr: ast.expr, call_node: ast.Call
    ) -> tuple[str | None, DataType | None] | None:
        """Resolve ``<expr>.name.<method>(...)`` to ``(output_name, dtype)``
        (issue #56).

        Probed (polars 1.41.2): the rename applies to the expression's
        CURRENT output name — an earlier ``.alias`` included — while
        ``keep`` restores the chain's ROOT column name, overriding any
        earlier ``.alias`` or name transform. A trailing ``.alias`` after
        the name method wins (handled naturally: ``analyze_select_expr``
        strips it before this runs). The dtype is never changed; the
        ``*_fields`` variants transform a Struct receiver's FIELD names
        instead (dtype transform, output name unchanged).

        ``(None, dtype)`` means the output name is unknowable (non-literal
        argument, ``map``, unmodeled methods like ``replace``) — the
        select / with_columns layer opens the result frame so the column
        is not provably absent downstream. Returns ``None`` when the
        receiver expression itself isn't recognised.
        """
        inner_name, inner_type = self.analyze_select_expr(inner_expr)
        if inner_name is None and inner_type is None:
            # Unrecognised receiver (a bare selector reaching expression
            # level, a frame variable, ...) — not claimed as a chain.
            return None
        if method == "keep":
            root = self._find_deep_col(inner_expr)
            return (root if root is not None else inner_name), inner_type
        if method in ("prefix", "suffix"):
            arg = _call_arg(call_node, position=0, name=method)
            lit = _str_constant(arg) if arg is not None else None
            if lit is None or inner_name is None:
                return None, inner_type
            new_name = lit + inner_name if method == "prefix" else inner_name + lit
            return new_name, inner_type
        if method == "to_uppercase":
            return (inner_name.upper() if inner_name is not None else None), inner_type
        if method == "to_lowercase":
            return (inner_name.lower() if inner_name is not None else None), inner_type
        if method in ("prefix_fields", "suffix_fields"):
            kwarg = "prefix" if method == "prefix_fields" else "suffix"
            arg = _call_arg(call_node, position=0, name=kwarg)
            lit = _str_constant(arg) if arg is not None else None
            base = inner_type.inner if isinstance(inner_type, Nullable) else inner_type
            if lit is not None and isinstance(base, Struct):
                renamed = Struct(
                    {
                        (lit + f if method == "prefix_fields" else f + lit): t
                        for f, t in base.fields.items()
                    }
                )
                result: DataType = (
                    Nullable(renamed) if isinstance(inner_type, Nullable) else renamed
                )
                return inner_name, result
            # Non-literal argument, or a non-Struct / unresolved receiver
            # (a probed runtime InvalidOperationError, but flagging it is
            # out of scope) — the field names are unknowable.
            return inner_name, None
        if method in ("map", "map_fields"):
            unknowable = "column name" if method == "map" else "struct field names"
            self.warnings.append(
                tag(
                    UNTYPED_CALLABLE,
                    f"name.{method}: the callable cannot be evaluated statically, "
                    f"so the output {unknowable} cannot be inferred. Rename with "
                    f"explicit `.alias(...)` / literal prefix-suffix methods to "
                    f"keep the schema precise.",
                )
            )
            if method == "map_fields":
                return inner_name, None
            return None, inner_type
        # Unmodeled ``.name`` method (``replace``, future additions): every
        # name method preserves the dtype; the output name is unknowable.
        return None, inner_type

    def _suggest_dtype_for_undeclared_column(
        self, errors_before: int, target: DataType | None
    ) -> None:
        """Attach a ``suggested_dtype`` to a pple-undeclared-column fix raised since
        ``errors_before`` (issue #114).

        ``target`` is a STATICALLY-known dtype the column reference is
        constrained to — e.g. the explicit ``.cast(T)`` target — that the
        editor can declare on the schema. Renders it through the shared
        :func:`render_dtype_annotation`; an ``Unknown`` / otherwise
        unrenderable target leaves the fix untouched (no guessed dtype). Only
        a pple-undeclared-column :class:`TaggedError` that already carries a ``fix`` object is
        enriched (an unknown schema file means there was no fix to complete).
        """
        if target is None:
            return
        suggested = render_dtype_annotation(target)
        if suggested is None:
            return
        for err in self.errors[errors_before:]:
            fix = getattr(err, "fix", None)
            if (
                isinstance(err, str)
                and err.startswith(f"[{UNDECLARED_COLUMN}]")
                and isinstance(fix, dict)
                and "suggested_dtype" not in fix
            ):
                fix["suggested_dtype"] = suggested

    def _analyze_method_chain(self, node: ast.expr) -> tuple[str | None, DataType | None] | None:
        """Analyze ``pl.col("x").<method>(...)`` style chains.

        Returns ``(default_name, dtype)`` or ``None`` if the node isn't a
        recognised method chain. ``(name, None)`` means the node *is* a
        chain on that column but the method's result dtype is unknown —
        the caller registers the column as ``Unknown`` so later references
        still resolve.
        """
        if not isinstance(node, ast.Call):
            return None
        if not isinstance(node.func, ast.Attribute):
            return None
        method = node.func.attr
        receiver = node.func.value

        # when/then/otherwise chains (issues #37/#40), recognised by walking
        # the chain back to the ``pl.when(...)`` root. Handled before the
        # generic receiver analysis below — the partial chain links
        # (``pl.when(...)`` / ``.then(...)``) don't resolve on their own.
        if method in ("then", "otherwise"):
            when_result = self._analyze_when_chain(node)
            if when_result is not None:
                return when_result

        # Sub-namespace: ``pl.col("x").str.contains(...)``,
        # ``pl.col("ts").dt.year()``, ``pl.col("xs").list.get(0)``,
        # ``pl.col("s").struct.field("name")``, ``pl.col("b").bin.size()``
        # etc. — the recognised accessor names are exactly the keys of the
        # receiver-validity table.
        if isinstance(receiver, ast.Attribute) and receiver.attr in _NAMESPACE_VALID_DTYPES:
            ns = receiver.attr
            col_name, col_type = self.analyze_select_expr(receiver.value)
            # Receiver-dtype validation (issue #31): a known dtype outside
            # the namespace's accepted set is a guaranteed runtime
            # InvalidOperationError. Unknown / unresolved receivers stay
            # silent; valid receivers fall through to dispatch unchanged.
            code_point = (
                ns == "str" and method == "from_code_point" and polars_profile().str_from_code_point
            )
            if col_type is not None and not _base_is_unknown(col_type):
                base = col_type.inner if isinstance(col_type, Nullable) else col_type
                if code_point:
                    # ``str.from_code_point`` (polars 2.2.0) is the one
                    # ``.str`` method whose receiver is an integer column
                    # (probed: float / String / Boolean raise).
                    if not isinstance(base, (*INTEGER_DTYPES, Null)):
                        subject = f"column '{col_name}'" if col_name else "the receiver expression"
                        self.errors.append(
                            tag(
                                WRONG_NAMESPACE_DTYPE,
                                f"`.str.from_code_point()` requires an integer column, "
                                f"but {subject} is {col_type} — polars raises "
                                f"InvalidOperationError at runtime",
                            )
                        )
                        return col_name, None
                elif not isinstance(base, _NAMESPACE_VALID_DTYPES[ns]):
                    subject = f"column '{col_name}'" if col_name else "the receiver expression"
                    runtime_error = _NAMESPACE_RUNTIME_ERROR.get(ns, "InvalidOperationError")
                    self.errors.append(
                        tag(
                            WRONG_NAMESPACE_DTYPE,
                            f"`.{ns}` accessor requires "
                            f"{_NAMESPACE_EXPECTED_DESC[ns]}, but {subject} is "
                            f"{col_type} — polars raises {runtime_error} "
                            f"at runtime",
                        )
                    )
                    # One clear error; the output column degrades to Unknown.
                    return col_name, None
            if self._check_removed_api(ns, method, node):
                return col_name, None
            # Struct.field needs the field name (positional arg) — pass the
            # whole call node so the dispatcher can look at it.
            ns_result = self._dispatch_namespace_method(ns, method, col_type, node)
            if ns_result is None:
                # Unmodeled namespace method on a receiver that passed the
                # dtype-validity gate above: the column degrades — warn
                # (backlog B-4). Unresolved/Unknown receivers stay silent (the
                # degradation happened upstream). Honor the (name, Unknown)
                # contract (issue #144, #8 principle): the column still exists
                # at runtime under ``col_name``, so register it as Unknown
                # rather than discarding it — otherwise a positional select
                # hard-fails (FP) and a with_columns keeps the stale precise
                # dtype (FN).
                if col_type is not None and not _base_is_unknown(col_type):
                    self.warnings.append(_unmodeled_method_warning(f".{ns}.{method}()"))
                return col_name, None
            return col_name, ns_result

        # ``.name`` namespace (issue #56): renames the OUTPUT column (or
        # struct FIELDS for the ``*_fields`` variants) — the dtype is
        # never changed. NOT a dtype-validated namespace (works on any
        # column), so it is deliberately absent from _NAMESPACE_VALID_DTYPES.
        if isinstance(receiver, ast.Attribute) and receiver.attr == "name":
            name_result = self._analyze_name_method(method, receiver.value, node)
            if name_result is not None:
                return name_result

        # Warning watermark: the ``cast`` branch below retracts a pplw-unmodeled-method the
        # receiver analysis emits when the cast repairs the degradation.
        warnings_before_receiver = len(self.warnings)
        # Error watermark: a ``pl.col("x").cast(T)`` on an undeclared-column
        # pple-undeclared-column island raises the pple-undeclared-column inside the receiver lookup (before
        # the cast is seen). The explicit cast STATICALLY constrains the
        # column to ``T``, so enrich that just-emitted pple-undeclared-column fix with a
        # ``suggested_dtype`` so the editor can write a complete field (issue
        # #114). Only the receiver's NEW errors are considered.
        errors_before_receiver = len(self.errors)
        receiver_result = self.analyze_select_expr(receiver)
        receiver_name, receiver_type = receiver_result
        if receiver_type is None and receiver_name is None:
            # Receiver wasn't recognised. Before bailing, if this is a
            # ``.cast(T)`` whose target is statically known, attach the
            # suggested dtype to a pple-undeclared-column fix the receiver lookup raised
            # (issue #114).
            if method == "cast" and node.args:
                self._suggest_dtype_for_undeclared_column(
                    errors_before_receiver, _resolve_pl_dtype(node.args[0])
                )
            # Receiver wasn't recognised — bail out.
            return None

        if self._check_removed_api("expr", method, node):
            return receiver_name, None

        # ``is_in``: validate the element dtype against the receiver dtype
        # (issue #33) before falling through to the Boolean predicate path.
        # Unresolvable arguments / receivers stay silent.
        if method == "is_in" and node.args and receiver_type is not None:
            element_dtype = self._is_in_element_dtype(node.args[0])
            if element_dtype is not None:
                receiver_inner = (
                    receiver_type.inner if isinstance(receiver_type, Nullable) else receiver_type
                )
                element_inner = (
                    element_dtype.inner if isinstance(element_dtype, Nullable) else element_dtype
                )
                if _is_in_invalid(receiver_inner, element_inner):
                    self.errors.append(
                        tag(
                            INCOMPATIBLE_OPERANDS,
                            f"is_in: cannot check for List({element_inner}) values in "
                            f"{receiver_inner} data — polars raises "
                            f"InvalidOperationError at runtime; cast an operand first",
                        )
                    )
            # The result dtype is Boolean either way — handled just below.

        # Boolean predicates always produce Boolean; column name carried through.
        if method in self._BOOLEAN_PREDICATE_METHODS:
            return receiver_name, Boolean()

        # ``not_`` left the Boolean-predicate family (issue #72): Boolean
        # receivers negate, integer receivers get a dtype-preserving
        # bitwise NOT, everything else raises — see _NOT_VALID_RECEIVERS.
        if method == "not_":
            return receiver_name, self._not_dtype(receiver_type, op_desc="not_")

        # ``fill_nan`` replaces NaN floats only — nulls are untouched, so the
        # receiver's nullability flows through unchanged (issue #124).
        if method == "fill_nan":
            return receiver_name, receiver_type

        # ``fill_null`` removes nulls only when the fill provably covers every
        # null row. A literal / non-null expression fill strips the Nullable
        # wrapper (the historical behaviour); but a ``strategy=`` fill leaves a
        # leading/trailing (or whole-column) null unfilled, and a nullable
        # expression fill can plug a null back in — both keep the receiver
        # Nullable (issue #124, mirroring ``infer_shift_fill``).
        if method == "fill_null":
            if receiver_type is None:
                return receiver_name, Boolean()
            receiver_nullable = isinstance(receiver_type, Nullable)
            receiver_inner = receiver_type.inner if receiver_nullable else receiver_type
            strategy_kw = next((kw for kw in node.keywords if kw.arg == "strategy"), None)
            has_strategy = strategy_kw is not None and not (
                isinstance(strategy_kw.value, ast.Constant) and strategy_kw.value.value is None
            )
            fill_node = (
                node.args[0]
                if node.args
                else next((kw.value for kw in node.keywords if kw.arg == "value"), None)
            )
            # A ``strategy=`` fill (or no fill node) carries no value dtype and
            # can leave a leading/trailing null unfilled — nothing changes.
            if has_strategy or fill_node is None:
                return receiver_name, receiver_type
            # A bare numeric literal fits/widens the receiver and removes every
            # null (issue #156); polars applies that supertype even on a
            # null-free column, so it is independent of receiver nullability.
            fitted = _literal_fill_result(receiver_inner, fill_node)
            if fitted is not None:
                return receiver_name, fitted
            # Any other fill is an expression (or a non-numeric literal): the
            # result dtype is the supertype of receiver and fill (issue #158,
            # like ``shift(fill_value=<expr>)``); an unresolved fill keeps the
            # receiver dtype rather than guessing.
            fill_dtype = self._resolve_fill_value_dtype(fill_node)
            if fill_dtype is None:
                return receiver_name, receiver_inner if receiver_nullable else receiver_type
            if isinstance(fill_dtype, Null):
                # ``fill_null(None)`` / ``pl.lit(None)`` is a no-op — nulls stay.
                return receiver_name, receiver_type
            fill_inner, fill_nullable = (
                (fill_dtype.inner, True)
                if isinstance(fill_dtype, Nullable)
                else (fill_dtype, False)
            )
            merged = supertype(receiver_inner, fill_inner)
            result_inner = merged if merged is not None else receiver_inner
            # A null survives only where BOTH sides are null (issue #124), so
            # the result is Nullable iff the receiver was AND the fill can be.
            if receiver_nullable and fill_nullable:
                return receiver_name, Nullable(result_inner)
            return receiver_name, result_inner

        # ``Expr.filter(...)`` is row-subsetting: the dtype is preserved
        # (Nullable wrapper included — nulls may survive the predicate).
        # Predicate sub-expressions are validated so missing-column refs
        # surface pple-column-not-found (issue #23: conditional aggregation chains like
        # ``pl.col("v").filter(pred).sum()``) and a known non-Boolean
        # predicate dtype surfaces pple-non-boolean-predicate (issue #28). A bare string is a
        # column reference, not a Utf8 literal. Kwargs are equality
        # constraints — boolean by construction, no dtype flag.
        if method == "filter":
            for arg in node.args:
                _, pred_dtype = self._resolve_expr_or_col_str(arg)
                pred_error = _nonboolean_predicate_error(pred_dtype)
                if pred_error is not None:
                    self.errors.append(pred_error)
            for kw in node.keywords:
                self._validate_subexpr(kw.value)
            return receiver_name, receiver_type

        # ``Expr.drop_nulls()`` removes the null rows, so the result keeps
        # the receiver dtype with the Nullable wrapper stripped.
        if method == "drop_nulls":
            if isinstance(receiver_type, Nullable):
                return receiver_name, receiver_type.inner
            return receiver_name, receiver_type

        # Float-returning numeric methods. Strictly typed receivers
        # (issue #62) — see the probed matrix on
        # ``_FLOAT_RETURN_INVALID_RECEIVERS``; Unknown / unresolved
        # receivers stay silent (Float64, the pre-existing default). A
        # Float32 receiver keeps Float32 (probed); every other accepted
        # receiver yields Float64.
        if method in self._FLOAT_RETURN_METHODS:
            inner = receiver_type.inner if isinstance(receiver_type, Nullable) else receiver_type
            invalid = (
                self._FLOAT_RETURN_INVALID_RECEIVERS_2X[method]
                if polars_profile().strict_float_math_receivers
                else self._FLOAT_RETURN_INVALID_RECEIVERS[method]
            )
            if inner is not None and isinstance(inner, invalid):
                self.errors.append(
                    tag(
                        NON_NUMERIC_OPERAND,
                        f"{method}: operation not supported for dtype {inner} — "
                        f"polars raises an error at runtime",
                    )
                )
                return receiver_name, None
            result: DataType = Float32() if isinstance(inner, Float32) else Float64()
            if isinstance(receiver_type, Nullable):
                result = Nullable(result)
            return receiver_name, result

        # ``Expr.over(...)`` — windowed expression. Every partition / order
        # key must exist on the frame (issue #32; same gap class as sort
        # #29). Keys come from the positional args plus the
        # ``partition_by=`` / ``order_by=`` kwargs — polars resolves string
        # kwargs as column names too (verified 1.41.2).
        #
        # The result dtype depends on ``mapping_strategy=`` (issue #45;
        # probed): the default "group_to_rows" and "explode" preserve the
        # dtype; "join" gathers a multi-valued expression into a
        # ``List(<element dtype>)`` per row (inner nullability kept inside
        # the list) but broadcasts a scalar-per-group expression unchanged.
        # An unknown / non-literal strategy degrades to Unknown.
        if method == "over":
            # Grouped-context panic cells (backlog N-5): product on UInt128
            # panics in rust inside ANY grouped evaluation — over windows
            # included, not just group_by().agg() (probed, polars 1.41.2 and
            # 1.44.2). The receiver's dtype
            # was inferred with the lenient "select" context; re-check the
            # cell here. Every panic cell is width-preserving, so the
            # aggregation's output dtype (= ``receiver_type``) equals its
            # input dtype.
            if (
                receiver_type is not None
                and isinstance(receiver, ast.Call)
                and isinstance(receiver.func, ast.Attribute)
            ):
                over_agg = agg_function_for(receiver.func.attr)
                if over_agg is not None and grouped_agg_panics(over_agg, receiver_type):
                    self.errors.append(
                        tag(
                            GROUPBY,
                            f"over: {receiver.func.attr} on {receiver_type} panics in "
                            f"rust at runtime in a grouped (window) context — probed "
                            f"(polars 1.41.2). The same reduction is valid in a plain "
                            f"select; cast the column to a wider dtype first",
                        )
                    )
            key_nodes: list[ast.expr] = list(node.args)
            strategy: str | None = "group_to_rows"
            for kw in node.keywords:
                if kw.arg in ("partition_by", "order_by"):
                    key_nodes.append(kw.value)
                elif kw.arg == "mapping_strategy":
                    strategy = _str_constant(kw.value)
            for key_node in key_nodes:
                self._check_over_key(key_node)
            if strategy in ("group_to_rows", "explode"):
                return receiver_name, receiver_type
            if strategy == "join":
                cardinality = self._over_receiver_cardinality(receiver)
                if cardinality == "scalar":
                    return receiver_name, receiver_type
                if cardinality == "vector" and receiver_type is not None:
                    return receiver_name, ListT(receiver_type)
                return receiver_name, None
            return receiver_name, None

        # Dtype-preserving methods. The numeric-only elementwise members
        # are strictly typed (issue #62) — see the probed matrix on
        # ``_ELEMENTWISE_INVALID_RECEIVERS``. An invalid receiver dtype is
        # a guaranteed runtime InvalidOperationError -> pple-non-numeric-operand and the
        # output degrades to Unknown; Unknown receivers stay silent.
        if method in self._DTYPE_PRESERVING_METHODS and receiver_type is not None:
            invalid = self._ELEMENTWISE_INVALID_RECEIVERS.get(method)
            if invalid is not None:
                inner = (
                    receiver_type.inner if isinstance(receiver_type, Nullable) else receiver_type
                )
                if isinstance(inner, invalid):
                    self.errors.append(
                        tag(
                            NON_NUMERIC_OPERAND,
                            f"{method}: operation not supported for dtype {inner} — "
                            f"polars raises InvalidOperationError at runtime",
                        )
                    )
                    return receiver_name, None
            # ``clip`` never widens (unlike fill_null/shift): a literal bound
            # outside the integer column's range is a provable conversion
            # failure — InvalidOperationError on every call (issue #156).
            if method == "clip":
                inner = (
                    receiver_type.inner if isinstance(receiver_type, Nullable) else receiver_type
                )
                if type(inner) in INTEGER_DTYPES:
                    bounds = [*node.args[:2]]
                    bounds += [
                        kw.value for kw in node.keywords if kw.arg in ("lower_bound", "upper_bound")
                    ]
                    for bound in bounds:
                        value = _arith_literal_value(bound)
                        if isinstance(value, int) and not _int_value_fits(inner, value):
                            self.errors.append(
                                tag(
                                    INVALID_CAST,
                                    f"clip: bound {value} is out of range for dtype {inner} "
                                    f"— polars raises InvalidOperationError (conversion "
                                    f"failed) on every call",
                                )
                            )
                            return receiver_name, None
            if method in ("round", "floor", "ceil") and polars_profile().decimal_widening:
                return receiver_name, self._decimal_rounding_2x(method, receiver_type, node)
            return receiver_name, receiver_type

        # Cumulative reducers are strictly typed (issue #49) — see the
        # probed matrix on ``_CUM_INVALID_RECEIVERS``. An invalid receiver
        # dtype is a guaranteed runtime InvalidOperationError -> pple-non-numeric-operand and
        # the output degrades to Unknown; Unknown receivers stay silent.
        if method in self._CUM_INVALID_RECEIVERS and receiver_type is not None:
            cum_invalid = (
                self._CUM_INVALID_RECEIVERS_2X
                if polars_profile().cum_minmax_strings
                else self._CUM_INVALID_RECEIVERS
            )
            inner = receiver_type.inner if isinstance(receiver_type, Nullable) else receiver_type
            if isinstance(inner, Unknown):
                return receiver_name, receiver_type
            if isinstance(inner, cum_invalid[method]):
                self.errors.append(
                    tag(
                        NON_NUMERIC_OPERAND,
                        f"{method}: operation not supported for dtype {inner} — "
                        f"polars raises InvalidOperationError at runtime",
                    )
                )
                return receiver_name, None
            result_inner: DataType = inner
            if method == "cum_sum":
                if isinstance(inner, self._CUM_SUM_INT64_RECEIVERS):
                    result_inner = Int64()
                elif isinstance(inner, Boolean):
                    result_inner = UInt32()
                elif isinstance(inner, Decimal):
                    result_inner = Decimal(38, inner.scale)
            elif method == "cum_prod" and isinstance(inner, self._CUM_PROD_INT64_RECEIVERS):
                result_inner = Int64()
            return receiver_name, _wrap_like(receiver_type, result_inner)

        # cum_count never raises: UInt32 for every receiver dtype (probed
        # incl. the dtypes the other cumulatives reject).
        if method == "cum_count":
            return receiver_name, UInt32()

        # ``pct_change`` divides — NOT dtype-preserving (issue #71; it left
        # the shift-like family below). Probed matrix on
        # ``_PCT_CHANGE_INVALID_RECEIVERS``: float receivers keep their
        # width, every other accepted receiver yields Float64, invalid
        # receivers flag pple-non-numeric-operand. The head slot is always null and there is
        # no fill_value parameter, so the result is always Nullable.
        if method == "pct_change" and receiver_type is not None:
            inner = receiver_type.inner if isinstance(receiver_type, Nullable) else receiver_type
            if isinstance(inner, Unknown):
                return receiver_name, Nullable(inner)
            if isinstance(inner, self._PCT_CHANGE_INVALID_RECEIVERS):
                self.errors.append(
                    tag(
                        NON_NUMERIC_OPERAND,
                        f"pct_change: operation not supported for dtype {inner} — "
                        f"polars raises an error at runtime",
                    )
                )
                return receiver_name, None
            if isinstance(inner, (Float16, Float32)):
                return receiver_name, Nullable(inner)
            return receiver_name, Nullable(Float64())

        # Shift-like: head positions become NULL → wrap in Nullable. Only
        # ``shift`` takes a fill (``shift(n, *, fill_value=...)`` — keyword
        # only, probed): a non-null fill plugs the shifted-in slots, so the
        # receiver's own nullability is preserved instead (issue #43);
        # ``diff`` has no fill_value parameter.
        if method in self._SHIFT_LIKE_METHODS and receiver_type is not None:
            if method == "shift":
                fill_node = next((kw.value for kw in node.keywords if kw.arg == "fill_value"), None)
                if fill_node is not None:
                    fill_result = self._shift_fill_dtype(receiver_type, fill_node)
                    if fill_result is not None:
                        return receiver_name, fill_result
                    # A null fill (fill_value=None / pl.lit(None)) behaves
                    # like no fill (probed) — fall through to the wrap.
            inner = receiver_type.inner if isinstance(receiver_type, Nullable) else receiver_type
            if method == "diff":
                # ``diff`` is a subtraction, not a dtype-preserving window
                # (issue #46). Probed (polars 1.41.2): a temporal receiver
                # (Date / Datetime — any tz — / Time / Duration) yields
                # Duration, keeping the receiver's time unit (issue #66;
                # Date is us-based and Time ns-based, both probed); an
                # unsigned-int receiver widens to the signed dtype of the
                # next width (UInt8 -> Int16, UInt16 -> Int32,
                # UInt32 -> Int64, UInt64 -> Int64; UInt128 has no wider
                # signed dtype and stays UInt128). Signed ints and floats
                # keep their dtype — the generic wrap below.
                if isinstance(inner, (Datetime, Duration)):
                    return receiver_name, Nullable(Duration(unit=inner.unit))
                if isinstance(inner, Date):
                    return receiver_name, Nullable(Duration(unit="us"))
                if isinstance(inner, Time):
                    return receiver_name, Nullable(Duration(unit="ns"))
                widened = _DIFF_UNSIGNED_WIDENING.get(type(inner))
                if widened is not None:
                    return receiver_name, Nullable(widened)
            return receiver_name, Nullable(inner)

        # Rolling reductions returning Float64 — except a Float32 receiver,
        # which keeps Float32 (probed 1.41.2; backlog N-2 — Float16 is NOT
        # width-preserved: it widens to Float64). Rows whose window holds
        # fewer than ``min_samples`` (default: window_size) values are null
        # (probed 1.41.2; issue #57), so the result is Nullable unless the
        # call provably fills every window (see _rolling_min_samples_total).
        # rolling_std/rolling_var additionally need an explicit ``ddof=0``:
        # the default ddof=1 is null on 1-sample windows. String / Null
        # receivers are accepted by polars but yield an ALL-null Float64
        # column (probed), so they stay Nullable regardless; a Nullable
        # receiver stays Nullable too (an all-null window is null even with
        # min_samples=1).
        if method in self._ROLLING_FLOAT_METHODS and receiver_type is not None:
            inner = receiver_type.inner if isinstance(receiver_type, Nullable) else receiver_type
            if (
                method == "rolling_std"
                and isinstance(inner, Duration)
                and not polars_profile().duration_std
            ):
                # Probed 2.1.0: std on Duration was removed in polars 2.0.
                self.errors.append(
                    tag(
                        NON_NUMERIC_OPERAND,
                        f"{method}: operation not supported for dtype {inner} on "
                        f"polars 2.x — polars raises InvalidOperationError at runtime",
                    )
                )
                return receiver_name, None
            rolling_float: DataType = Float32() if isinstance(inner, Float32) else Float64()
            total = _rolling_min_samples_total(method, node, self._const_int)
            if method in ("rolling_std", "rolling_var"):
                total = total and _rolling_ddof_zero(node, self._const_int)
            if (
                total
                and not isinstance(receiver_type, Nullable)
                and not isinstance(inner, (Utf8, Null))
            ):
                return receiver_name, rolling_float
            return receiver_name, Nullable(rolling_float)

        # Dtype-carrying rolling reducers (rolling_sum/min/max): strictly
        # typed receivers — the probed matrix on
        # ``_ROLLING_INVALID_RECEIVERS`` flags pple-non-numeric-operand and degrades the
        # output to Unknown (issue #57; the family was deferred in #49).
        # Valid cells follow the same windowed-nullability rule as the
        # Float64 family above; rolling_sum upcasts narrow ints to Int64
        # and Boolean to UInt32 (probed, mirrors cum_sum). Unknown
        # receivers stay silent.
        if method in self._ROLLING_INVALID_RECEIVERS and receiver_type is not None:
            inner = receiver_type.inner if isinstance(receiver_type, Nullable) else receiver_type
            if isinstance(inner, Unknown):
                return receiver_name, receiver_type
            if isinstance(inner, self._ROLLING_INVALID_RECEIVERS[method]):
                self.errors.append(
                    tag(
                        NON_NUMERIC_OPERAND,
                        f"{method}: operation not supported for dtype {inner} — "
                        f"polars raises InvalidOperationError at runtime",
                    )
                )
                return receiver_name, None
            result_inner: DataType = inner
            if method == "rolling_sum":
                if isinstance(inner, self._ROLLING_SUM_INT64_RECEIVERS):
                    result_inner = Int64()
                elif isinstance(inner, Boolean):
                    result_inner = UInt32()
            if isinstance(receiver_type, Nullable) or not _rolling_min_samples_total(
                method, node, self._const_int
            ):
                return receiver_name, Nullable(result_inner)
            return receiver_name, result_inner

        # ``rank(method=...)`` — the ranking method decides the dtype: the
        # default "average" returns Float64; the count-based methods return
        # polars' IDX dtype (UInt32). The receiver's Nullable wrapper is
        # preserved on the result.
        if method == "rank" and receiver_type is not None:
            rank_method = "average"
            if node.args:
                cand = _str_constant(node.args[0])
                if cand is not None:
                    rank_method = cand
            for kw in node.keywords:
                if kw.arg == "method":
                    cand = _str_constant(kw.value)
                    if cand is not None:
                        rank_method = cand
            if rank_method == "average":
                return receiver_name, _wrap_like(receiver_type, Float64())
            if rank_method in ("min", "max", "dense", "ordinal", "random"):
                return receiver_name, _wrap_like(receiver_type, UInt32())
            return None

        # ``pl.col("x").map_elements(fn, return_dtype=pl.Float64)`` /
        # ``map_batches(fn, return_dtype=...)``. The return type is what the
        # user declared; without ``return_dtype`` it's uninferable, so we
        # fall back to the receiver dtype and emit ``pplw-missing-return-dtype`` so the user
        # knows to add the kwarg.
        if method in ("map_elements", "map_batches"):
            for kw in node.keywords:
                if kw.arg == "return_dtype":
                    declared = _resolve_pl_dtype(kw.value)
                    if declared is not None:
                        if receiver_type is not None and isinstance(receiver_type, Nullable):
                            return receiver_name, Nullable(declared)
                        return receiver_name, declared
            self.warnings.append(
                tag(
                    MISSING_RETURN_DTYPE,
                    f"{method}: no `return_dtype=` was supplied, so polypolarism "
                    f"falls back to the receiver dtype. Add e.g. "
                    f"`return_dtype=pl.Float64` to make the result type precise.",
                )
            )
            return receiver_name, receiver_type if receiver_type is not None else Boolean()

        # ``pl.col("x").pipe(callable)`` — expression-level pipe. Use the
        # registry when possible; warn for lambda / external names.
        if method == "pipe" and node.args:
            callable_arg = node.args[0]
            if isinstance(callable_arg, ast.Name):
                func_info = self.registry.get(callable_arg.id)
                if func_info is not None and func_info.signature is not None:
                    declared_return = func_info.signature.return_type
                    if declared_return is not None:
                        # Helper has a frame return; not directly usable as expr dtype,
                        # but the same machinery can carry frame-returning expr pipes.
                        # Treat as receiver-typed for column inference here.
                        return receiver_name, receiver_type if receiver_type else Boolean()
                # Unknown callable in expr.pipe — uninferable.
                self.warnings.append(
                    tag(
                        UNRESOLVED_PIPE,
                        f"expr.pipe: callable '{callable_arg.id}' is not annotated "
                        f"or not in this module. The expression's return dtype "
                        f"cannot be inferred precisely.",
                    )
                )
                return receiver_name, receiver_type if receiver_type else Boolean()
            if isinstance(callable_arg, ast.Lambda):
                self.warnings.append(
                    tag(
                        UNTYPED_CALLABLE,
                        "expr.pipe: a lambda was passed; promote it to a top-level "
                        "function with a typed signature so polypolarism can infer "
                        "the return dtype.",
                    )
                )
                return receiver_name, receiver_type if receiver_type else Boolean()

        # Aggregation-style methods used outside of group_by — return reduction dtype.
        # Reuses the same map as analyze_agg_expr.
        agg_map: dict[str, AggFunction] = {
            "sum": AggFunction.SUM,
            "mean": AggFunction.MEAN,
            "count": AggFunction.COUNT,
            # ``Expr.len()`` counts nulls too; same UInt32 dtype (issue #23).
            "len": AggFunction.COUNT,
            "n_unique": AggFunction.N_UNIQUE,
            "first": AggFunction.FIRST,
            "last": AggFunction.LAST,
            "min": AggFunction.MIN,
            "max": AggFunction.MAX,
            "std": AggFunction.STD,
            "var": AggFunction.VAR,
            "median": AggFunction.MEDIAN,
            "quantile": AggFunction.QUANTILE,
            "product": AggFunction.PRODUCT,
        }
        if method in agg_map and receiver_type is not None:
            try:
                result_type = infer_agg_result_type(
                    agg_map[method],
                    receiver_type,
                    # Expression-level aggs are whole-frame reductions unless
                    # the agg chain fallback re-entered us (backlog N-5).
                    context="agg" if self._in_agg_chain else "select",
                )
            except GroupByTypeError as e:
                self.errors.append(tag(GROUPBY, str(e)))
                return receiver_name, receiver_type
            if method == "quantile" and _quantile_list_arg(node):
                # ``quantile([q1, ...])`` (issue #170): one value per
                # requested quantile -> ``List(<scalar quantile dtype>)`` in
                # select / with_columns. Grouped context (``agg``, the
                # ``group_by().quantile([...])`` shorthand) raises SchemaError
                # "expected expression of dtype 'numeric' for quantile, got
                # 'list[f64]'" — eager and lazy, polars 1.41.2 and 2.2.0.
                if self._in_agg_chain:
                    self.errors.append(
                        tag(
                            GROUPBY,
                            "quantile with a list of quantiles is not supported in "
                            "group_by().agg() (polars raises SchemaError); "
                            "aggregate one quantile per expression instead",
                        )
                    )
                    return receiver_name, None  # type: ignore[return-value]
                return receiver_name, ListT(result_type)
            if self._in_agg_chain and grouped_agg_always_null(agg_map[method], receiver_type):
                self.warnings.append(_all_null_agg_warning(agg_map[method], receiver_type))
            # std/var with an explicit literal ``ddof=0`` are total on
            # non-empty input (probed 1.41.2: singleton group -> 0.0), so
            # the Nullable wrap from ``infer_agg_result_type`` is undone;
            # the receiver's own nullability still propagates (an all-null
            # window stays null even with ddof=0). The inferred width
            # (Float64, or Float32 for a Float32 receiver — backlog N-2)
            # is kept as-is.
            if (
                method in ("std", "var")
                and _stdvar_ddof_zero(node)
                and isinstance(result_type, Nullable)
                and isinstance(result_type.inner, (Float32, Float64))
            ):
                result_type = _wrap_like(receiver_type, result_type.inner)
            return receiver_name, result_type

        # ``cast(pl.<dtype>)`` chained directly on column. A structurally
        # impossible source -> target pair flags pple-invalid-cast (issue #34) and the
        # output degrades to Unknown — fabricating the target dtype would
        # hide declared-type mismatches downstream. ``strict=False`` exempts
        # nothing: the probed-invalid pairs fail in both modes.
        if method == "cast" and node.args:
            target = _resolve_pl_dtype(node.args[0])
            if target is not None and receiver_type is not None:
                receiver_inner = (
                    receiver_type.inner if isinstance(receiver_type, Nullable) else receiver_type
                )
                if _cast_invalid(receiver_inner, target):
                    self.errors.append(
                        tag(
                            INVALID_CAST,
                            f"cast: {receiver_inner} cannot be cast to {target} — "
                            f"polars raises InvalidOperationError even with "
                            f"strict=False",
                        )
                    )
                    return receiver_name, None
                if _has_strict_false_kw(node):
                    nn = _cast_nonstrict_nullable(receiver_inner, target)
                    if nn is not None:
                        return receiver_name, nn
                return receiver_name, _wrap_like(receiver_type, target)
            if target is not None:
                # Receiver dtype was uninferable (e.g. ``.interpolate()``)
                # but the explicit cast pins the result dtype. The cast is
                # exactly the repair pplw-unmodeled-method asks for, so retract any pplw-unmodeled-method
                # the receiver chain just emitted (backlog B-4).
                self.warnings[warnings_before_receiver:] = [
                    w
                    for w in self.warnings[warnings_before_receiver:]
                    if not w.startswith(f"[{UNMODELED_METHOD}]")
                ]
                return receiver_name, target

        # Unrecognised method on a resolved receiver: it IS a chain on this
        # column, the dtype just can't be inferred. Surface the name so the
        # column stays registered (as Unknown) instead of vanishing from the
        # tracked schema (issue #8). When the receiver dtype was precisely
        # known, the degradation is worth a warning (backlog B-4) — an
        # already-degraded receiver stays silent so one unmodeled call does
        # not cascade into a warning per chained method.
        if receiver_type is not None and not _base_is_unknown(receiver_type):
            self.warnings.append(_unmodeled_method_warning(f".{method}()"))
        return receiver_name, None

    def _extract_lit_type(self, node: ast.expr) -> DataType | None:
        """Extract type from pl.lit(value) or pl.lit(value, dtype=T) expression."""
        if not isinstance(node, ast.Call):
            return None
        if not isinstance(node.func, ast.Attribute):
            return None
        if node.func.attr != "lit":
            return None
        if not (isinstance(node.func.value, ast.Name) and node.func.value.id == "pl"):
            return None
        # Honor explicit dtype= keyword argument (issue #100).
        for kw in node.keywords:
            if kw.arg == "dtype":
                explicit = _resolve_pl_dtype(kw.value)
                if explicit is not None:
                    # pl.lit(None, dtype=T) produces a nullable T column.
                    if (
                        node.args
                        and isinstance(node.args[0], ast.Constant)
                        and node.args[0].value is None
                    ):
                        return Nullable(explicit)
                    return explicit
                break
        # No dtype=: infer from the literal value.
        if node.args and isinstance(node.args[0], ast.Constant):
            value = node.args[0].value
            if value is None or isinstance(value, (bool, int, float, str, bytes)):
                return infer_lit(value)
        return None


def _string_constants(node: ast.expr) -> list[str] | None:
    """The string literal(s) tested for membership, or ``None``.

    Recognizes a single ``"a"`` (``ast.Constant``) and a literal set / list /
    tuple of string constants (``{"a", "b"}``). Any non-string element or a
    non-literal container disqualifies the whole form — only fully syntactic
    column-name sets narrow.
    """
    if isinstance(node, ast.Constant):
        return [node.value] if isinstance(node.value, str) else None
    if isinstance(node, (ast.Set, ast.List, ast.Tuple)):
        names: list[str] = []
        for elt in node.elts:
            if isinstance(elt, ast.Constant) and isinstance(elt.value, str):
                names.append(elt.value)
            else:
                return None
        return names or None
    return None


def _columns_source_var(node: ast.expr) -> str | None:
    """The frame variable name in a ``df.columns`` / ``df.schema`` /
    ``set(df.columns)`` membership source, or ``None``.

    Only the exact ``Name`` receiver is recognized (``df``); aliasing through
    another expression is out of scope (issue #109).
    """
    # ``set(df.columns)`` — unwrap one set(...) call.
    if (
        isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id == "set"
        and len(node.args) == 1
    ):
        node = node.args[0]
    if (
        isinstance(node, ast.Attribute)
        and node.attr in ("columns", "schema")
        and isinstance(node.value, ast.Name)
    ):
        return node.value.id
    return None


def _column_membership_guard(test: ast.expr) -> tuple[str, frozenset[str], bool] | None:
    """Recognize a column-membership predicate and return
    ``(var_name, columns, is_positive)`` or ``None`` (issue #109).

    ``is_positive`` is True when the predicate asserts presence in its own
    (true) branch:

    - ``"a" in df.columns`` / ``"a" in df.schema``            -> positive
    - ``"a" not in df.columns``                               -> negative
    - ``{"a", "b"} <= set(df.columns)`` (and ``>=`` flipped)  -> positive
    - ``set(df.columns) >= {"a", "b"}``                       -> positive
    - ``{"a", "b"}.issubset(df.columns / set(df.columns))``   -> positive

    Only a single comparison operator is recognized (chained compares such as
    ``a in b in c`` are ignored).
    """
    # ``{"a", "b"}.issubset(df.columns)`` — a method call, not a Compare.
    if (
        isinstance(test, ast.Call)
        and isinstance(test.func, ast.Attribute)
        and test.func.attr == "issubset"
        and len(test.args) == 1
    ):
        names = _string_constants(test.func.value)
        var = _columns_source_var(test.args[0])
        if names is not None and var is not None:
            return var, frozenset(names), True
        return None

    if not (isinstance(test, ast.Compare) and len(test.ops) == 1):
        return None
    op = test.ops[0]
    left = test.left
    right = test.comparators[0]

    if isinstance(op, (ast.In, ast.NotIn)):
        names = _string_constants(left)
        var = _columns_source_var(right)
        if names is not None and var is not None:
            return var, frozenset(names), isinstance(op, ast.In)
        return None

    # Subset relations: ``{...} <= set(df.columns)`` / ``set(df.columns) >= {...}``.
    if isinstance(op, ast.LtE):
        names = _string_constants(left)
        var = _columns_source_var(right)
        if names is not None and var is not None:
            return var, frozenset(names), True
    elif isinstance(op, ast.GtE):
        names = _string_constants(right)
        var = _columns_source_var(left)
        if names is not None and var is not None:
            return var, frozenset(names), True
    return None


def _branch_always_exits(body: list[ast.stmt]) -> bool:
    """True when the branch's last top-level statement is a ``return`` or
    ``raise`` — i.e. control never falls through to the code after the ``if``.

    Only the simplest unconditional form is recognized; nested conditional
    exits are intentionally out of scope (sound to ignore: we just decline
    to propagate the narrowing past the ``if``).
    """
    return bool(body) and isinstance(body[-1], (ast.Return, ast.Raise))


def _narrow_present(frame: FrameType, columns: frozenset[str]) -> FrameType:
    """A copy of ``frame`` with each name in ``columns`` pinned present at
    ``Unknown`` dtype (issue #109 — presence-only, not dtype).

    Already-present columns keep their declared spec (a guard never overwrites
    a known dtype with ``Unknown``). The copy is deep enough that mutating the
    narrowed frame downstream never leaks into the unnarrowed binding.
    """
    new_columns = dict(frame.columns)
    changed = False
    for name in columns:
        if name not in new_columns:
            new_columns[name] = ColumnSpec(dtype=Unknown(), presence_only=True)
            changed = True
    if not changed:
        return frame
    narrowed = copy.copy(frame)
    narrowed.columns = new_columns
    # A pinned column clears a stale absence mark (issue #78).
    narrowed.absent = frame.absent - columns
    return narrowed


def _intersect_frame_types(a: FrameType, b: FrameType) -> FrameType:
    """Column-level merge for if/else merge points (issues #95, #107).

    Keeps columns present in BOTH frames — a column absent on one path can't
    be relied on downstream. A column whose ColumnSpec matches exactly is kept
    as-is; one that differs only in dtype/nullability is unified to the common
    supertype (issue #107: ``Float64`` ⊔ ``Float64?`` = ``Float64?``) rather
    than dropped, and stays required only if required on both paths. Genuinely
    incompatible dtypes (no unifier) degrade to ``Unknown`` so the column
    survives (gradual typing) instead of producing a false ``column not
    found`` downstream.
    """
    cols: dict[str, ColumnSpec] = {}
    for col, a_spec in a.columns.items():
        b_spec = b.columns.get(col)
        if b_spec is None:
            continue
        if a_spec == b_spec:
            cols[col] = a_spec
            continue
        try:
            unified = unify_types(a_spec.dtype, b_spec.dtype)
        except TypeUnificationError:
            unified = Unknown()
        cols[col] = ColumnSpec(dtype=unified, required=a_spec.required and b_spec.required)
    return FrameType(
        cols,
        strict=a.strict or b.strict,
        rest=a.rest if a.rest == b.rest else None,
        is_lazy=a.is_lazy,
        coerce=a.coerce and b.coerce,
        absent=a.absent | b.absent,
    )


class FunctionBodyAnalyzer(_RemovedApiCheck, ast.NodeVisitor):
    """Analyze a function body to track DataFrame types."""

    def __init__(
        self,
        input_types: dict[str, FrameType],
        errors: list[str],
        registry: FunctionRegistry | None = None,
        schema_registry: SchemaRegistry | None = None,
        warnings: list[str] | None = None,
        class_registry: ClassRegistry | None = None,
        current_class_name: str | None = None,
        module_consts: dict[str, str | list[str] | int] | None = None,
        reported_broken_schemas: set[str] | None = None,
        reported_degraded_schemas: set[str] | None = None,
        trace: list[TraceEvent] | None = None,
        param_relax_info: dict[str, tuple[str, Span]] | None = None,
    ):
        self.input_types = input_types
        self.errors = errors
        # Schema name -> (param_name, annotation Span) for the "relax the
        # param" pple-undeclared-column helper (Batch B, Request 4). Only carries schemas
        # bound to exactly one frame-typed parameter, so a pple-undeclared-column on a frame
        # from that schema can name the parameter and its annotation range.
        # Empty for nested / probe analyses — the helper fields are then
        # simply omitted.
        self.param_relax_info: dict[str, tuple[str, Span]] = param_relax_info or {}
        # Inference trace sink (``--verbose``). ``None`` disables
        # collection entirely so the default path pays no rendering cost.
        self.trace = trace
        # Schema names already flagged pple-broken-schema-annotation for this function (issue #69).
        # Shared with ``analyze_function`` (signature sites) so a broken
        # schema is reported once per function however many annotation /
        # validate sites reference it.
        self._reported_broken_schemas: set[str] = (
            reported_broken_schemas if reported_broken_schemas is not None else set()
        )
        # Same dedup contract for pplw-unrecognized-annotation (issue #77): schemas with
        # unrecognized field annotations, warned once per function.
        self._reported_degraded_schemas: set[str] = (
            reported_degraded_schemas if reported_degraded_schemas is not None else set()
        )
        # Non-fatal advisories. Owned externally so nested analyses can append.
        self.warnings: list[str] = warnings if warnings is not None else []
        self.registry = registry or FunctionRegistry()
        self.schema_registry = schema_registry or SchemaRegistry()
        self.class_registry = class_registry or ClassRegistry()
        # Name of the class enclosing the function being analysed (None for
        # module-level functions). Used to resolve ``self.method()`` /
        # ``cls.method()`` to a class-local method's return annotation.
        self.current_class_name = current_class_name
        # Module-level ``NAME = "lit"`` / ``NAME = ["a", "b"]`` / ``N = 1``
        # constants, collected by ``analyze_source``. Read-only here;
        # function-local constants in ``var_consts`` shadow them.
        self.module_consts: dict[str, str | list[str] | int] = module_consts or {}
        # Track variable -> FrameType mapping
        self.var_types: dict[str, FrameType] = dict(input_types)
        # Per-variable list of all possible FrameTypes from if/else branches
        # (issue #95). Populated by visit_If when branches diverge; cleared on
        # unconditional reassignment. _collect_return_frames expands these so
        # the checker validates every branch path, not just the intersection.
        self.var_alt_types: dict[str, list[FrameType]] = {}
        # Track variable -> FrameList element type (for partition_by results
        # and any other op that yields a list of frames).
        self.var_lists: dict[str, FrameType] = {}
        # Track variable -> class name for ``var = ClassName()`` assignments,
        # so a later ``var.method()`` call can resolve to the class's method.
        self.var_classes: dict[str, str] = {}
        # Track function-local ``var = "lit"`` / ``var = ["a", "b"]`` /
        # ``var = 1`` constants so column-spec arguments passed by name
        # (``join(on=key)``, ``unpivot(on=cols)``, ...) and int-valued call
        # args (rolling ``min_samples``/``window_size``/``ddof``; backlog
        # B-5) can be resolved. Reassigning the name to anything
        # non-constant drops the entry.
        self.var_consts: dict[str, str | list[str] | int] = {}
        # The representative inferred return (last collected) — kept for
        # JSON summaries / hover / eager-lazy display. Every return point
        # is also recorded in ``return_frames`` so the checker validates
        # ALL of them (issues #94/#95), not just the last.
        self.return_type: FrameType | None = None
        self.return_frames: list[tuple[int, FrameType]] = []
        # Bare ``Schema.validate(df)`` narrowing only fires at the function's
        # top level. We toggle this off when descending into if/for/while/try.
        self._narrowing_enabled = True
        # Source positions (lineno, col_offset, method) that already got the
        # frame-level pplw-unmodeled-method — some call paths analyze the same node twice
        # (``.group_by(...).agg(...)`` infers the grouped receiver both for
        # its laziness and inside ``_infer_agg_call``), and the warning must
        # fire once per source call, not once per analysis.
        self._warned_frame_calls: set[tuple[int, int, str]] = set()
        # Same dedup for pple-removed-api: (lineno, col_offset, what).
        self._reported_removed: set[tuple[int, int, str]] = set()

    def _note_schema_use(self, schema_name: str) -> None:
        """Flag pple-broken-schema-annotation when a body site references a runtime-broken schema.

        Issue #69: ``x: DataFrame[Broken] = ...`` and ``Broken.validate(df)``
        crash at runtime even when the function signature is healthy. Once
        per schema per function (shared dedup set with the signature sites).

        Issue #77: the same body sites surface pplw-unrecognized-annotation when the schema has
        fields whose annotation degraded to Unknown dtype.
        """
        if schema_name not in self._reported_broken_schemas:
            error = _schema_definition_error(schema_name, self.schema_registry)
            if error is not None:
                self._reported_broken_schemas.add(schema_name)
                self.errors.append(error)
        if schema_name not in self._reported_degraded_schemas:
            warning = _schema_definition_warning(schema_name, self.schema_registry)
            if warning is not None:
                self._reported_degraded_schemas.add(schema_name)
                self.warnings.append(warning)

    def _visit_with_narrowing_disabled(self, node: ast.AST) -> None:
        prev = self._narrowing_enabled
        self._narrowing_enabled = False
        try:
            self.generic_visit(node)
        finally:
            self._narrowing_enabled = prev

    def visit_If(self, node: ast.If) -> None:
        # Fork: visit each branch independently so variables assigned
        # differently in if vs else get their types intersected at the
        # merge point (issue #95). Narrowing is disabled inside branches.
        saved_var_types = dict(self.var_types)
        saved_var_alt_types = dict(self.var_alt_types)
        prev_narrowing = self._narrowing_enabled
        self._narrowing_enabled = False

        # Column-membership guard (issue #109): ``if "a" in df.columns:`` proves
        # ``a`` present (at Unknown dtype) in the matching branch. The positive
        # fact ("a" present) lands in the true branch for ``in`` and in the
        # false branch for ``not in``.
        guard = _column_membership_guard(node.test)
        guard_var: str | None = None
        true_narrowing: frozenset[str] | None = None
        false_narrowing: frozenset[str] | None = None
        if guard is not None and guard[0] in self.var_types:
            guard_var, cols, is_positive = guard
            if is_positive:
                true_narrowing = cols
            else:
                false_narrowing = cols

        try:
            if guard_var is not None and true_narrowing is not None:
                self.var_types[guard_var] = _narrow_present(
                    self.var_types[guard_var], true_narrowing
                )
                self.var_alt_types.pop(guard_var, None)
            for stmt in node.body:
                self.visit(stmt)
            if_var_types = dict(self.var_types)
            if_var_alt_types = dict(self.var_alt_types)

            self.var_types = dict(saved_var_types)
            self.var_alt_types = dict(saved_var_alt_types)
            if guard_var is not None and false_narrowing is not None:
                self.var_types[guard_var] = _narrow_present(
                    self.var_types[guard_var], false_narrowing
                )
                self.var_alt_types.pop(guard_var, None)
            for stmt in node.orelse:
                self.visit(stmt)
            else_var_types = dict(self.var_types)
            else_var_alt_types = dict(self.var_alt_types)

            # Merge: intersect primary types; collect all branch possibilities
            # into var_alt_types so _collect_return_frames can check every path.
            merged: dict[str, FrameType] = {}
            merged_alts: dict[str, list[FrameType]] = dict(saved_var_alt_types)
            for var in set(if_var_types) | set(else_var_types):
                it = if_var_types.get(var)
                et = else_var_types.get(var)
                pt = saved_var_types.get(var)
                if it is not None and et is not None:
                    if_changed = it != pt
                    else_changed = et != pt
                    if if_changed or else_changed:
                        # All distinct types this var can take from each branch.
                        if_possible = if_var_alt_types.get(var) or [it]
                        else_possible = else_var_alt_types.get(var) or [et]
                        if if_changed and else_changed:
                            all_possible = if_possible + [
                                t for t in else_possible if t not in if_possible
                            ]
                            if len(all_possible) > 1:
                                merged_alts[var] = all_possible
                            merged[var] = it if it == et else _intersect_frame_types(it, et)
                        elif if_changed:
                            # No-else (or else unchanged) path keeps pre-if type.
                            if pt is not None:
                                all_possible = if_possible + [
                                    t for t in [pt] if t not in if_possible
                                ]
                                if len(all_possible) > 1:
                                    merged_alts[var] = all_possible
                            elif len(if_possible) > 1:
                                merged_alts[var] = if_possible
                            merged[var] = it
                        else:
                            # Only else changed; if/no-if path keeps pre-if type.
                            if pt is not None:
                                all_possible = else_possible + [
                                    t for t in [pt] if t not in else_possible
                                ]
                                if len(all_possible) > 1:
                                    merged_alts[var] = all_possible
                            elif len(else_possible) > 1:
                                merged_alts[var] = else_possible
                            merged[var] = et
                    else:
                        merged[var] = it
                elif it is not None:
                    merged[var] = it
                    if var in if_var_alt_types:
                        merged_alts[var] = if_var_alt_types[var]
                elif et is not None:
                    merged[var] = et
                    if var in else_var_alt_types:
                        merged_alts[var] = else_var_alt_types[var]
            self.var_types = merged
            self.var_alt_types = merged_alts

            # Early-exit propagation (issue #109): when one branch always
            # exits (``return`` / ``raise``), only the other branch falls
            # through, so the post-``if`` flow keeps that surviving branch's
            # bindings — including a guard narrowing. The classic idiom is
            # ``if "a" not in df.columns: raise`` ... then use ``a`` below.
            if guard_var is not None and guard_var in saved_var_types:
                body_exits = _branch_always_exits(node.body)
                else_exits = bool(node.orelse) and _branch_always_exits(node.orelse)
                survivor: dict[str, FrameType] | None = None
                survivor_alts: dict[str, list[FrameType]] | None = None
                if body_exits and not else_exits:
                    survivor, survivor_alts = else_var_types, else_var_alt_types
                elif else_exits and not body_exits:
                    survivor, survivor_alts = if_var_types, if_var_alt_types
                if survivor is not None and guard_var in survivor:
                    self.var_types = dict(survivor)
                    self.var_alt_types = dict(survivor_alts) if survivor_alts else {}
        finally:
            self._narrowing_enabled = prev_narrowing

    def visit_For(self, node: ast.For) -> None:
        # ``for part in df.partition_by(...):`` / ``for part in parts:`` —
        # bind the loop target to the FrameList element type so column
        # references inside the loop body resolve. The binding stays in
        # place after the loop, mirroring Python semantics.
        if isinstance(node.target, ast.Name):
            elem = self._resolve_frame_list_element(node.iter)
            if elem is not None:
                self.var_types[node.target.id] = elem
                self.var_alt_types.pop(node.target.id, None)
        self._visit_with_narrowing_disabled(node)

    def visit_AsyncFor(self, node: ast.AsyncFor) -> None:
        self._visit_with_narrowing_disabled(node)

    def visit_While(self, node: ast.While) -> None:
        self._visit_with_narrowing_disabled(node)

    def visit_Try(self, node: ast.Try) -> None:
        self._visit_with_narrowing_disabled(node)

    def visit_With(self, node: ast.With) -> None:
        self._visit_with_narrowing_disabled(node)

    def visit_AsyncWith(self, node: ast.AsyncWith) -> None:
        self._visit_with_narrowing_disabled(node)

    def visit_FunctionDef(self, node: ast.FunctionDef) -> None:
        """Do not descend into a nested function definition.

        Nested ``def`` / ``async def`` (and class) bodies are discovered and
        analyzed independently by ``analyze_source`` (issue #99), each under
        its own parameter/seed environment. Recursing into them from the
        enclosing scope's pass would analyze them under the WRONG variable
        bindings and double-report. The no-op also bounds the new
        out-of-function passes (issue #110): driving a body analyzer over a
        module's top-level statements (or a frame-untyped function body) must
        not spill into the functions and classes defined there."""

    def visit_AsyncFunctionDef(self, node: ast.AsyncFunctionDef) -> None:
        # Same rationale as visit_FunctionDef.
        pass

    def visit_ClassDef(self, node: ast.ClassDef) -> None:
        # Same rationale as visit_FunctionDef: class bodies and their methods
        # are analyzed independently; the enclosing scope's pass stops here.
        pass

    def visit_Return(self, node: ast.Return) -> None:
        """Handle return statements.

        Records EVERY return point (issue #95) and expands a conditional
        expression return into one point per arm (issue #94), so the
        checker validates all of them against the declared type."""
        if node.value is None:
            return
        frames = self._collect_return_frames(node.value)
        self._note_frame_cast(node.value, frames)
        for frame in frames:
            if frame is None:
                continue
            self.return_type = frame
            self.return_frames.append((node.lineno, frame))
            if self.trace is not None:
                self.trace.append(
                    TraceEvent(
                        lineno=node.lineno,
                        col=node.col_offset,
                        label="return",
                        result=frame.render(),
                    )
                )

    def _note_frame_cast(self, raw_value: ast.expr, inner_types: list[FrameType | None]) -> None:
        """Emit pplw-ignored-cast when ``typing.cast(DataFrame[Schema], value)`` is used
        in a return / assignment position (issue #102).

        polypolarism does NOT honor the cast as a schema assertion: it infers
        ``value``'s real schema and checks THAT (sound — ``@pa.check_types``
        validates the actual frame at runtime regardless of the cast, so a
        lying cast fails at runtime too). The note makes that visible; users
        coming from mypy (where ``cast`` silences the checker) otherwise
        wonder why the cast had no effect. ``inner_types`` is the
        already-inferred type(s) of the cast argument — passed in so this does
        not re-infer (which would duplicate any diagnostics on ``value``).
        """
        if not (
            isinstance(raw_value, ast.Call)
            and _is_cast_func(raw_value.func)
            and len(raw_value.args) >= 2
        ):
            return
        schema_name = frame_annotation_schema_name(
            raw_value.args[0], self.schema_registry.frame_aliases
        )
        if schema_name is None:
            return
        # (b) when the cast argument's real schema is unknown/open — the
        # assertion is accepted but not verifiable; (a) when it is a concrete
        # closed frame — the cast is inert, the real schema is what's checked.
        unverified = not inner_types or any(t is None or t.rest is not None for t in inner_types)
        if unverified:
            self.warnings.append(
                tag(
                    IGNORED_CAST,
                    f"typing.cast to frame schema '{schema_name}' over an "
                    f"unknown/open frame was accepted as an UNVERIFIED assumption: "
                    f"polypolarism does not honor cast as a schema assertion and "
                    f"cannot check the source frame's columns.",
                )
            )
        else:
            self.warnings.append(
                tag(
                    IGNORED_CAST,
                    f"typing.cast to frame schema '{schema_name}' is not honored as "
                    f"a schema assertion; polypolarism checks the cast argument's "
                    f"actual inferred schema instead. Use # type: ignore[pple-return-type] to "
                    f"suppress a resulting mismatch if the cast is intentional.",
                )
            )

    def _collect_return_frames(self, node: ast.expr) -> list[FrameType | None]:
        """All frames a return expression can yield. A conditional
        expression (``A if cond else B``) contributes both arms; a name
        that was assigned different types in if/else branches contributes
        all branch possibilities; any other expression contributes its
        single inferred frame (or ``None`` when it cannot be inferred)."""
        node = _unwrap_cast(node)
        if isinstance(node, ast.IfExp):
            return self._collect_return_frames(node.body) + self._collect_return_frames(node.orelse)
        # Expand all branch possibilities so the checker validates each path.
        if isinstance(node, ast.Name) and node.id in self.var_alt_types:
            return list(self.var_alt_types[node.id])
        return [self._infer_expr_type(node)]

    def visit_Expr(self, node: ast.Expr) -> None:
        """Bare expression statement; recognise ``Schema.validate(df)``.

        Two independent effects fire on a statement-position validate:
        (1) the always-raises argument check — the same proof run in return /
        assigned position (issue #154), so an assertion-style call that provably
        raises is not silently accepted; it runs regardless of nesting, matching
        return position. (2) variable narrowing — flow-sensitive, so it only
        fires at the function body's top level (``_narrowing_enabled``; visits
        inside if/for/while/try/with clear the flag).
        """
        inner = _unwrap_cast(node.value)
        if not isinstance(inner, ast.Call):
            return
        call = inner
        if not isinstance(call.func, ast.Attribute):
            return
        if call.func.attr != "validate":
            return
        schema_node = call.func.value
        if not isinstance(schema_node, ast.Name):
            return
        schema_ft = self.schema_registry.to_frame_type(schema_node.id)
        if schema_ft is None or not call.args:
            return
        self._note_schema_use(schema_node.id)
        flags = self._patito_validate_flags(call, schema_node.id)
        # (1) Always-raises check (issue #154). Infer the argument and compare
        # against the schema, honouring the relaxing kwargs — bare-statement
        # expressions are otherwise not analysed, so this is the only place the
        # discarded-result validate gets checked.
        arg_type = self._infer_expr_type(call.args[0])
        self._check_validate_argument(schema_node.id, schema_ft, arg_type, flags)
        # (2) Narrowing (flow-scoped, top level only).
        if not self._narrowing_enabled:
            return
        # ``allow_missing_columns=True``: a passing validate does not prove the
        # schema's missing columns exist, so it must NOT narrow the variable to
        # the full schema shape (issue #150) — leave its type untouched.
        if "allow_missing_columns" in flags:
            return
        arg = call.args[0]
        if isinstance(arg, ast.Name) and arg.id in self.var_types:
            # Preserve laziness from the variable being narrowed.
            schema_ft.is_lazy = self.var_types[arg.id].is_lazy
            # Patito ``allow_superfluous_columns=True`` keeps the input's
            # extras, so the narrowed frame stays open (ADR-0010 #4).
            if self._validate_opens_extras(call, schema_node.id):
                schema_ft.rest = RowVar(schema_node.id)
            self.var_types[arg.id] = schema_ft
            self.var_alt_types.pop(arg.id, None)

    def visit_Assign(self, node: ast.Assign) -> None:
        """Handle variable assignments."""
        if len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
            var_name = node.targets[0].id
            # Any reassignment invalidates a previously recorded constant;
            # it is re-recorded below if the new RHS is again a literal.
            self.var_consts.pop(var_name, None)
            # Reassignment supersedes branch alternatives recorded by visit_If.
            self.var_alt_types.pop(var_name, None)
            # ``parts = df.partition_by("k")`` — bind to FrameList element type.
            list_elem = self._infer_frame_list(node.value)
            if list_elem is not None:
                self.var_lists[var_name] = list_elem
                self.var_types.pop(var_name, None)
                self.var_classes.pop(var_name, None)
                self.generic_visit(node)
                return
            inferred = self._infer_expr_type(node.value)
            self._note_frame_cast(node.value, [inferred])
            if inferred:
                self.var_types[var_name] = inferred
                self.var_lists.pop(var_name, None)
                self.var_classes.pop(var_name, None)
                if self.trace is not None:
                    self.trace.append(
                        TraceEvent(
                            lineno=node.lineno,
                            col=node.col_offset,
                            label=f"{var_name} = …",
                            result=inferred.render(),
                        )
                    )
            else:
                # ``obj = ClassName()`` — track the class for later
                # ``obj.method()`` resolution.
                cls_name = self._instance_class_name(node.value)
                if cls_name is not None:
                    self.var_classes[var_name] = cls_name
                    self.var_types.pop(var_name, None)
                    self.var_lists.pop(var_name, None)
                else:
                    # ``key = "id"`` / ``cols = ["a", "b"]`` / ``ms = 1`` —
                    # record the constant for column-spec / int-arg
                    # resolution.
                    const_val: str | list[str] | int | None = _str_constant(node.value)
                    if const_val is None:
                        const_val = _str_list_or_tuple(node.value)
                    if const_val is None:
                        const_val = _int_literal(node.value)
                    if const_val is not None:
                        self.var_consts[var_name] = const_val
                        self.var_types.pop(var_name, None)
                        self.var_lists.pop(var_name, None)
                        self.var_classes.pop(var_name, None)
        self.generic_visit(node)

    def _instance_class_name(self, node: ast.expr) -> str | None:
        """If ``node`` is ``ClassName(...)`` for a class we know about,
        return ``ClassName``; otherwise ``None``."""
        if (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Name)
            and node.func.id in self.class_registry
        ):
            return node.func.id
        return None

    # -- constant resolution ----------------------------------------------

    def _lookup_const(self, name: str) -> str | list[str] | int | None:
        """Look up a constant binding: function-locals shadow module-level."""
        if name in self.var_consts:
            return self.var_consts[name]
        return self.module_consts.get(name)

    def _const_str(self, node: ast.expr) -> str | None:
        """Resolve ``node`` to a string: a literal, or a ``Name`` bound to a
        string constant (function-local, falling back to module-level)."""
        s = _str_constant(node)
        if s is not None:
            return s
        if isinstance(node, ast.Name):
            val = self._lookup_const(node.id)
            if isinstance(val, str):
                return val
        return None

    def _const_str_list(self, node: ast.expr) -> list[str] | None:
        """Resolve ``node`` to a list of strings: a list/tuple literal, or a
        ``Name`` bound to a string-list constant (locals shadow module)."""
        lst = _str_list_or_tuple(node)
        if lst is not None:
            return lst
        if isinstance(node, ast.Name):
            val = self._lookup_const(node.id)
            if isinstance(val, list):
                return val
        return None

    def _int_consts(self) -> dict[str, int]:
        """Snapshot of the int-constant bindings visible at this statement
        (function locals shadow module-level; backlog B-5). Handed to
        ``ExpressionAnalyzer`` so int-valued call args resolve like
        literals. ``type(...) is int`` keeps bools out, mirroring
        ``_int_literal``."""
        merged: dict[str, str | list[str] | int] = {**self.module_consts, **self.var_consts}
        return {name: val for name, val in merged.items() if type(val) is int}

    def _resolve_method_call(self, node: ast.Call) -> FrameType | None:
        """Resolve ``self.foo() / cls.foo() / Class().foo() / obj.foo()`` to
        the callee's annotated ``DataFrame[Schema]`` return type.

        Returns ``None`` when the receiver isn't class-typed, the method
        isn't in the class, or it has no DataFrame-shaped return
        annotation. Argument validation is intentionally skipped here —
        the goal is to recover the return type so chains like
        ``self._load() -> self._transform(...)`` keep their type through
        method boundaries.
        """
        if not isinstance(node.func, ast.Attribute):
            return None
        method_name = node.func.attr
        receiver = node.func.value

        receiver_class: str | None = None
        if isinstance(receiver, ast.Name):
            if receiver.id in ("self", "cls") and self.current_class_name is not None:
                receiver_class = self.current_class_name
            elif receiver.id in self.var_classes:
                receiver_class = self.var_classes[receiver.id]
            elif receiver.id in self.class_registry:
                # ``Class.method()`` — static/classmethod called without
                # instantiation. Same lookup table as the instance form.
                receiver_class = receiver.id
        elif isinstance(receiver, ast.Call):
            receiver_class = self._instance_class_name(receiver)

        if receiver_class is None:
            return None

        method_info = self.class_registry.get_method(receiver_class, method_name)
        if method_info is None or method_info.signature is None:
            return None
        # Non-strict return schemas bind open at call sites (issue #81).
        return _call_result_frame(method_info.signature.return_type, method_name)

    def visit_AnnAssign(self, node: ast.AnnAssign) -> None:
        """Handle annotated assignments like: df: DataFrame[Schema] = expr."""
        if isinstance(node.target, ast.Name):
            var_name = node.target.id
            # Any reassignment invalidates a previously recorded constant;
            # it is re-recorded below if the new RHS is again a literal.
            self.var_consts.pop(var_name, None)
            self.var_alt_types.pop(var_name, None)
            # Try to get type from a Pandera DataFrame[Schema] annotation
            # (no field spans: a local annotation is not a body-producing
            # PRIMARY span — issue #110).
            frame_type, _ = _resolve_declared_type(node.annotation, self.schema_registry)
            if frame_type is not None:
                annotated_schema = frame_annotation_schema_name(
                    node.annotation, self.schema_registry.frame_aliases
                )
                if annotated_schema is not None:
                    self._note_schema_use(annotated_schema)
                self.var_types[var_name] = frame_type
                # Walk the RHS so expression-level warnings (e.g. pplw-data-dependent-schema
                # from pivot) and column-resolution errors surface, and
                # check the annotation against the inferred frame
                # (ADR-0005). The annotation wins for the variable's
                # static type either way — one clear diagnostic at the
                # assignment, no downstream cascade.
                if node.value:
                    inferred = self._infer_expr_type(node.value)
                    if inferred is not None:
                        self._check_annotation_against_inferred(
                            node.annotation, frame_type, inferred
                        )
                return
            # Fall back to inference from value
            if node.value:
                inferred = self._infer_expr_type(node.value)
                if inferred:
                    self.var_types[var_name] = inferred
                else:
                    # ``key: str = "id"`` / ``ms: int = 1`` — record
                    # constants the same way un-annotated assignments do.
                    const_val: str | list[str] | int | None = _str_constant(node.value)
                    if const_val is None:
                        const_val = _str_list_or_tuple(node.value)
                    if const_val is None:
                        const_val = _int_literal(node.value)
                    if const_val is not None:
                        self.var_consts[var_name] = const_val
        self.generic_visit(node)

    def _check_annotation_against_inferred(
        self,
        annotation: ast.expr,
        declared: FrameType,
        inferred: FrameType,
    ) -> None:
        """ADR-0005 two-direction rule: check a variable annotation against
        the inferred RHS schema.

        The forward comparison reuses the checker's verdict engine, so every
        leniency rule (Unknown compatibility, open-frame skips, ``coerce``)
        applies — a pivot/Unknown RHS never contradicts its annotation.
        Forward failures are then classified by the REVERSE direction:

        - ``declared <: inferred`` holds — a pure *narrowing assertion*
          (non-null over nullable, required over optional): allowed,
          surfaced as pplw-unbacked-narrowing with the runtime-backed upgrade.
        - neither direction holds (unrelated dtype, provably-absent
          column, strict extras, eager/lazy mismatch): pple-annotation-conflict error — the
          annotation re-interprets the frame as something it provably is
          not.
        """
        # Function-level import: checker imports analyzer at module level
        # (check_source -> analyze_source), so the reverse import must be
        # deferred to call time to avoid the cycle.
        from polypolarism.checker import _is_coercible_difference, _subtype_verdict

        narrowings: list[str] = []
        contradictions: list[str] = []
        if declared.is_lazy != inferred.is_lazy:
            declared_kind = "LazyFrame" if declared.is_lazy else "DataFrame"
            inferred_kind = "LazyFrame" if inferred.is_lazy else "DataFrame"
            contradictions.append(
                f"annotation declares {declared_kind} but the expression is {inferred_kind}"
            )
        for col_name, declared_spec in declared.columns.items():
            inferred_spec = inferred.columns.get(col_name)
            if inferred_spec is None:
                if declared_spec.required and inferred.rest is None:
                    if inferred.strict:
                        # Only a STRICT inferred frame proves absence; a
                        # non-strict schema tolerates extra runtime columns,
                        # so declaring one is a narrowing assertion
                        # (issue #63).
                        contradictions.append(
                            f"column '{col_name}' ({declared_spec.dtype}) is provably "
                            f"absent from the inferred frame"
                        )
                    else:
                        narrowings.append(
                            f"column '{col_name}' ({declared_spec.dtype}) is declared "
                            f"but not guaranteed by the (non-strict) inferred frame"
                        )
                continue
            if declared_spec.required and not inferred_spec.required:
                # Asserting an optional column always-present is the
                # column-existence flavor of narrowing.
                narrowings.append(
                    f"column '{col_name}': declared always-present but inferred optional"
                )
                continue
            verdict = _subtype_verdict(inferred_spec.dtype, declared_spec.dtype)
            if verdict.ok:
                continue
            if declared.coerce and _is_coercible_difference(
                inferred_spec.dtype, declared_spec.dtype
            ):
                # Sound at return positions (check_types really coerces at
                # runtime), but annotations are runtime-inert — relying on
                # coerce here is an unbacked re-type (issue #64). The
                # validate remedy in the warning text WOULD coerce.
                narrowings.append(
                    f"column '{col_name}': declared {declared_spec.dtype} but "
                    f"inferred {inferred_spec.dtype} relies on coerce=True, "
                    f"which annotations do not run"
                )
                continue
            detail = (
                f"column '{col_name}': declared {declared_spec.dtype} but "
                f"inferred {inferred_spec.dtype}"
            )
            if _subtype_verdict(declared_spec.dtype, inferred_spec.dtype).ok:
                narrowings.append(detail)
            else:
                contradictions.append(detail)
        if declared.strict:
            for col_name, inferred_spec in inferred.columns.items():
                if col_name not in declared.columns:
                    contradictions.append(
                        f"extra column '{col_name}' ({inferred_spec.dtype}) "
                        f"contradicts the strict annotation"
                    )
        if contradictions:
            self.errors.append(
                tag(
                    ANNOTATION_CONFLICT,
                    f"annotation `{ast.unparse(annotation)}` re-interprets the "
                    "inferred frame as an unrelated type: "
                    + "; ".join(contradictions)
                    + ". Fix the annotation or the expression.",
                )
            )
        if narrowings:
            self.warnings.append(
                tag(
                    UNBACKED_NARROWING,
                    f"annotation `{ast.unparse(annotation)}` narrows the "
                    "inferred schema without runtime backing: "
                    + "; ".join(narrowings)
                    + ". Assert it with `Schema.validate(...)` (which retypes "
                    "the value), or widen the annotation.",
                )
            )

    def _infer_expr_type(self, node: ast.expr) -> FrameType | None:
        """Infer the FrameType of an expression."""
        # ``typing.cast(T, expr)`` / ``cast(T, expr)`` is a static-typing
        # passthrough — defer to the inner expression so existing narrowing
        # rules (Schema.validate, .pipe, etc.) keep working through the cast.
        node = _unwrap_cast(node)

        # Variable reference
        if isinstance(node, ast.Name):
            return self.var_types.get(node.id)

        # Subscript on a FrameList variable: ``parts[0]`` → element FrameType.
        # Whatever index expression the user wrote is irrelevant for typing —
        # every element shares the same schema.
        if isinstance(node, ast.Subscript) and isinstance(node.value, ast.Name):
            elem = self.var_lists.get(node.value.id)
            if elem is not None:
                return elem

        # Instance attribute ``self.<attr>`` / ``cls.<attr>`` stashed as a
        # frame in __init__ (issue #104). Resolve to a FRESH copy so
        # downstream laziness stamping and backward-narrowing pins never
        # mutate the shared class-attr entry.
        if (
            isinstance(node, ast.Attribute)
            and isinstance(node.value, ast.Name)
            and node.value.id in ("self", "cls")
        ):
            attr_ft = self.class_registry.attrs_for(self.current_class_name).get(node.attr)
            if attr_ft is not None:
                return FrameType(
                    columns=dict(attr_ft.columns),
                    strict=attr_ft.strict,
                    rest=attr_ft.rest,
                    is_lazy=attr_ft.is_lazy,
                    coerce=attr_ft.coerce,
                    absent=attr_ft.absent,
                    nonstrict_schema=attr_ft.nonstrict_schema,
                    schema_name=attr_ft.schema_name,
                )

        # Method call chain or function call
        if isinstance(node, ast.Call):
            return self._infer_call_type(node)

        # Conditional expression ``A if cond else B`` in a non-return
        # position (e.g. ``x = A if c else B``): usable as a single type
        # only when both arms agree. Divergent arms cannot be one frame,
        # so we decline (None) rather than silently pick one — the return
        # path handles divergence by checking each arm separately.
        if isinstance(node, ast.IfExp):
            body = self._infer_expr_type(node.body)
            orelse = self._infer_expr_type(node.orelse)
            if body is None:
                return orelse
            if orelse is None:
                return body
            return body if body == orelse else None

        return None

    # -- partition_by / FrameList helpers --------------------------------

    def _is_partition_by_call(self, node: ast.expr) -> bool:
        return (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and node.func.attr == "partition_by"
        )

    def _infer_frame_list(self, node: ast.expr) -> FrameType | None:
        """If ``node`` is a partition_by call (or names a FrameList variable),
        return the element FrameType. Otherwise ``None``."""
        if isinstance(node, ast.Name):
            return self.var_lists.get(node.id)
        if self._is_partition_by_call(node):
            assert isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
            receiver_type = self._infer_expr_type(node.func.value)
            if receiver_type is None:
                return None
            return self._compute_partition_element(receiver_type, node)
        return None

    def _compute_partition_element(self, receiver_type: FrameType, node: ast.Call) -> FrameType:
        """``df.partition_by(*by, include_key=True)`` element schema.

        Each partition has the same columns as the receiver, minus the
        partition keys when ``include_key=False``.
        """
        keys: list[str] = []
        for arg in node.args:
            single = self._const_str(arg)
            multi = self._const_str_list(arg)
            if single is not None:
                keys.append(single)
            elif multi is not None:
                keys.extend(multi)
        include_key = True
        for kw in node.keywords:
            if kw.arg == "include_key" and isinstance(kw.value, ast.Constant):
                include_key = bool(kw.value.value)
        if include_key:
            return receiver_type
        result_columns = {
            name: spec for name, spec in receiver_type.columns.items() if name not in keys
        }
        return FrameType(
            columns=result_columns,
            strict=receiver_type.strict,
            rest=receiver_type.rest,
        )

    def _resolve_frame_list_element(self, node: ast.expr) -> FrameType | None:
        """Reach the element type of ``for x in <node>:``.

        Accepts both already-bound variables (``parts``) and inline
        expressions (``df.partition_by("k")``).
        """
        return self._infer_frame_list(node)

    def _infer_call_type(self, node: ast.Call) -> FrameType | None:
        """Infer the type of a method or function call, tracing each
        frame-producing method step when the trace sink is armed.

        Chains emit receiver-first (the recursion bottoms out at the
        chain head), which is exactly source reading order."""
        result = self._infer_call_type_impl(node)
        if self.trace is not None and result is not None and isinstance(node.func, ast.Attribute):
            receiver = node.func.value
            head = f"{receiver.id}." if isinstance(receiver, ast.Name) else "…."
            self.trace.append(
                TraceEvent(
                    lineno=node.lineno,
                    col=node.col_offset,
                    label=f"{head}{node.func.attr}(…)",
                    result=result.render(),
                )
            )
        return result

    def _infer_call_type_impl(self, node: ast.Call) -> FrameType | None:
        """Infer the type of a method or function call."""
        # Function call: func_name(args)
        if isinstance(node.func, ast.Name):
            return self._infer_function_call_type(node)

        # Method call: obj.method(args)
        if isinstance(node.func, ast.Attribute):
            # Canonicalize through compat — currently a no-op (METHOD_ALIASES
            # is empty), but the entry-point exists so a future polars rename
            # can be absorbed in one line rather than across every dispatch
            # site below.
            method_name = canonicalize_method(node.func.attr)
            receiver = node.func.value

            # ``pl.concat([...], how=...)`` — top-level pl function, not a frame method.
            if isinstance(receiver, ast.Name) and receiver.id == "pl" and method_name == "concat":
                return self._infer_concat_call(node)

            # ``pl.DataFrame({...})`` / ``pl.LazyFrame({...})`` literal
            # constructors — the schema is read off the dict literal /
            # explicit ``schema=`` (issue #25).
            if (
                isinstance(receiver, ast.Name)
                and receiver.id == "pl"
                and method_name in ("DataFrame", "LazyFrame")
            ):
                return self._infer_frame_literal(node, lazy=method_name == "LazyFrame")

            # ``pl.read_parquet(...)`` / ``pl.scan_csv(...)`` — IO readers
            # whose schema only the data source knows (ADR-0006). The
            # result is an empty OPEN frame: column references resolve to
            # Unknown, shape-determining calls downstream close it, and
            # the eager/lazy bit is enforced.
            if isinstance(receiver, ast.Name) and receiver.id == "pl":
                if method_name in EAGER_READ_FUNCTIONS:
                    return FrameType({}, rest=RowVar(method_name), is_lazy=False)
                if method_name in LAZY_SCAN_FUNCTIONS:
                    return FrameType({}, rest=RowVar(method_name), is_lazy=True)

            # Pandera narrowing: Schema.validate(df) -> Schema's FrameType
            if method_name == "validate":
                schema_ft = self._infer_validate_call(node)
                if schema_ft is not None:
                    return schema_ft

            # User-defined method calls (``self.method()`` /
            # ``Class().method()`` / ``obj.method()``) whose callee is
            # annotated. Tried before the polars/Pandera method dispatch
            # so the method's return annotation wins, but only fires when
            # the receiver actually resolves to a known class — frame
            # methods like ``df.select(...)`` are unaffected.
            method_ft = self._resolve_method_call(node)
            if method_ft is not None:
                return method_ft

            # df.pipe(callable) — resolve in this order:
            #   1) ``Schema.validate``                      → schema's FrameType
            #   2) a typed/untyped helper in the registry   → its return type
            #   3) anything else                            → identity, with a pplw-unresolved-pipe
            if method_name == "pipe":
                receiver_type = self._infer_expr_type(receiver)
                piped = self._infer_pipe_call(node, receiver_type)
                if piped is not None:
                    return piped
                return receiver_type

            # LazyFrame ↔ DataFrame transitions: preserve column shape
            # but flip ``is_lazy`` so downstream eager/lazy validation works.
            if method_name in ("collect", "collect_async", "collect_batches"):
                receiver_type = self._infer_expr_type(receiver)
                self._check_removed_api("frame", method_name, node)
                if receiver_type is not None and not receiver_type.is_lazy:
                    self.errors.append(
                        tag(
                            LAZY_ONLY_METHOD,
                            f"`.{method_name}()` is only available on LazyFrame, "
                            f"but the receiver is a DataFrame. Drop the call — "
                            f"it's already eager.",
                        )
                    )
                return _set_lazy(receiver_type, False)
            if method_name == "lazy":
                return _set_lazy(self._infer_expr_type(receiver), True)

            # Handle .agg() call (comes after .group_by()). The receiver of
            # the group_by call is the underlying DataFrame/LazyFrame whose
            # laziness we need to preserve onto the agg result.
            if method_name == "agg":
                source = None
                if isinstance(receiver, ast.Call) and isinstance(receiver.func, ast.Attribute):
                    source = self._infer_expr_type(receiver.func.value)
                return _lazy_like(self._infer_agg_call(receiver, node), source)

            # ``group_by(...).map_groups(fn)`` (issue #87): the output
            # schema depends on the group function's body — statically
            # unknowable, same family as pivot/to_dummies — so emit the
            # pplw-data-dependent-schema annotate-the-result guidance instead of dying into the
            # generic "Could not infer return type". The annotated-
            # assignment escape then applies the user's schema through the
            # AnnAssign path. (``GroupBy.apply``, the old alias, no longer
            # exists on probed polars 1.37.0/1.41.2 — no alias handling.)
            if (
                method_name == "map_groups"
                and isinstance(receiver, ast.Call)
                and isinstance(receiver.func, ast.Attribute)
                and receiver.func.attr in ("group_by", "group_by_dynamic", "rolling")
            ):
                source = self._infer_expr_type(receiver.func.value)
                kind = "LazyFrame" if source is not None and source.is_lazy else "DataFrame"
                self.warnings.append(
                    tag(
                        DATA_DEPENDENT_SCHEMA,
                        f"group_by(...).map_groups: the output schema depends "
                        f"on the group function's body, so polypolarism cannot "
                        f"infer it. Assign the result to a "
                        f"`{kind}[Schema]`-annotated variable to give the "
                        f"analyser a schema to check against.",
                    )
                )
                return None

            # GroupBy shortcut methods removed in 2.0 (``group_by(...).count()``).
            if (
                isinstance(receiver, ast.Call)
                and isinstance(receiver.func, ast.Attribute)
                and receiver.func.attr in ("group_by", "group_by_dynamic", "rolling")
                and self._check_removed_api("group_by", method_name, node)
            ):
                return None

            # ``group_by(...).<agg>()`` shorthands (issue #169).
            if (
                method_name in _GROUPBY_SHORTHANDS
                and isinstance(receiver, ast.Call)
                and isinstance(receiver.func, ast.Attribute)
                and receiver.func.attr == "group_by"
            ):
                return self._infer_groupby_shorthand(receiver, node, method_name)

            # Handle other DataFrame methods
            receiver_type = self._infer_expr_type(receiver)
            if receiver_type is not None:
                if self._check_removed_api("frame", method_name, node):
                    return None
                self._validate_eager_lazy_method(method_name, receiver_type, node)
            if receiver_type:
                # All of these helpers operate on column shape only; the
                # eager/lazy bit is restamped via ``_lazy_like``.
                if method_name == "join":
                    return _lazy_like(self._infer_join_call(receiver_type, node), receiver_type)
                elif method_name in ("group_by", "group_by_dynamic", "rolling"):
                    # Opaque receiver — the actual frame type comes from .agg().
                    return None
                elif method_name == "join_asof":
                    return _lazy_like(
                        self._infer_join_asof_call(receiver_type, node), receiver_type
                    )
                elif method_name == "select":
                    return _lazy_like(self._infer_select_call(receiver_type, node), receiver_type)
                elif method_name == "with_columns":
                    return _lazy_like(
                        self._infer_with_columns_call(receiver_type, node), receiver_type
                    )
                elif method_name == "drop":
                    return _lazy_like(self._infer_drop_call(receiver_type, node), receiver_type)
                elif method_name == "rename":
                    return _lazy_like(self._infer_rename_call(receiver_type, node), receiver_type)
                elif method_name == "cast":
                    return _lazy_like(self._infer_cast_call(receiver_type, node), receiver_type)
                elif method_name == "drop_nulls":
                    return _lazy_like(
                        self._infer_drop_nulls_call(receiver_type, node), receiver_type
                    )
                elif method_name == "with_row_index":
                    return _lazy_like(
                        self._infer_with_row_index_call(receiver_type, node), receiver_type
                    )
                elif method_name == "filter":
                    return _lazy_like(self._infer_filter_call(receiver_type, node), receiver_type)
                elif method_name == "sort":
                    # Identity-shaped like the _IDENTITY_FRAME_METHODS
                    # fallback below, but the sort keys are validated
                    # (issue #29). Must be dispatched before that fallback —
                    # ``sort`` stays in the compat identity set.
                    return _lazy_like(self._infer_sort_call(receiver_type, node), receiver_type)
                elif method_name == "unique":
                    # Identity-shaped, but the ``subset=`` columns are
                    # validated (issue #35). Like ``sort``, dispatched before
                    # the identity fallback — ``unique`` stays in the compat
                    # identity set.
                    return _lazy_like(self._infer_unique_call(receiver_type, node), receiver_type)
                elif method_name == "explode":
                    return _lazy_like(self._infer_explode_call(receiver_type, node), receiver_type)
                elif method_name in ("vstack", "extend"):
                    # ``extend`` appends ROWS (memory-level vertical concat),
                    # schema-preserving like ``vstack`` — NOT a horizontal
                    # concat (issue #133).
                    return _lazy_like(self._infer_vstack_call(receiver_type, node), receiver_type)
                elif method_name == "hstack":
                    return _lazy_like(self._infer_hstack_call(receiver_type, node), receiver_type)
                elif method_name in ("unpivot", "melt"):
                    return _lazy_like(self._infer_unpivot_call(receiver_type, node), receiver_type)
                elif method_name == "unnest":
                    return _lazy_like(self._infer_unnest_call(receiver_type, node), receiver_type)
                elif method_name == "pivot":
                    return self._infer_pivot_call(receiver_type, node)
                elif method_name == "to_dummies":
                    return self._infer_to_dummies_call(receiver_type, node)
                elif method_name == "null_count":
                    return self._infer_null_count_call(receiver_type)
                elif method_name == "upsample":
                    return self._infer_upsample_call(receiver_type, node)
                elif method_name == "join_where":
                    return self._infer_join_where_call(receiver_type, node)
                elif method_name in _IDENTITY_FRAME_METHODS:
                    return receiver_type
                elif method_name in (
                    _LAZY_FRAME_RETURNING_METHODS
                    if receiver_type.is_lazy
                    else _EAGER_FRAME_RETURNING_METHODS
                ):
                    # Unmodeled frame-returning method on a tracked receiver:
                    # the variable silently untracks and every downstream
                    # check dies quietly — warn (backlog N-3). The probed
                    # frame-returning gate keeps terminal methods
                    # (``to_dicts``, ``write_*``, ``height``, ...) and
                    # unknown names (typos, plugin namespaces) silent; the
                    # receiver's laziness picks the probe set so a
                    # wrong-side call (eager-only method on a LazyFrame)
                    # keeps its precise pple-eager-only-method/pple-lazy-only-method without a warning
                    # piled on top. Deduped per source call: ``.agg()``
                    # chains analyze the grouped receiver twice (laziness
                    # probe + _infer_agg_call).
                    key = (node.lineno, node.col_offset, method_name)
                    if key not in self._warned_frame_calls:
                        self._warned_frame_calls.add(key)
                        self.warnings.append(
                            _unmodeled_method_warning(f".{method_name}()", frame=True)
                        )
                    return None

        return None

    def _validate_eager_lazy_method(self, method: str, receiver: FrameType, node: ast.Call) -> None:
        """Surface pple-eager-only-method / pple-lazy-only-method when an eager-only or lazy-only method is
        called on the wrong side of the eager / lazy split."""
        if receiver.is_lazy and method in _EAGER_ONLY_METHODS:
            self.errors.append(
                tag(
                    EAGER_ONLY_METHOD,
                    f"`.{method}()` is only available on DataFrame, but the "
                    f"receiver is a LazyFrame. Insert `.collect()` before "
                    f"`.{method}()` or work with the eager API throughout.",
                )
            )
        elif (not receiver.is_lazy) and method in _LAZY_ONLY_METHODS:
            self.errors.append(
                tag(
                    LAZY_ONLY_METHOD,
                    f"`.{method}()` is only available on LazyFrame, but the "
                    f"receiver is a DataFrame. Call `.lazy()` before "
                    f"`.{method}()` or use the eager equivalent.",
                )
            )

    def _check_validate_argument(
        self,
        schema_name: str,
        declared: FrameType,
        arg_type: FrameType | None,
        flags: frozenset[str] = frozenset(),
    ) -> None:
        """Provable input incompatibilities of ``Schema.validate(arg)`` (issue #89).

        Only proofs fire: a required column provably missing from the
        argument (closed frame / negative knowledge), a pinned dtype that
        cannot satisfy the declared one and is not coerce-repairable, and
        a REQUIRED pinned extra against ``strict=True`` (``"filter"``
        removes extras instead, and optional / unknown-open extras are
        value-dependent — issues #82/#84/#88). Mirrors the function-call
        argument checks: ``check_types`` and an explicit ``validate`` run
        the same validation.

        ``flags`` carries the Patito kwargs that relax those proofs (issue #150):
        ``allow_missing_columns`` legalises a missing required column, and
        ``allow_superfluous_columns`` / ``drop_superfluous_columns`` legalise an
        extra column against a strict schema.
        """
        if arg_type is None:
            return
        from polypolarism.checker import _is_coercible_difference

        allow_missing = "allow_missing_columns" in flags
        allow_extras = bool(flags & {"allow_superfluous_columns", "drop_superfluous_columns"})
        for col_name, declared_spec in declared.columns.items():
            arg_spec = arg_type.columns.get(col_name)
            if arg_spec is None:
                # Provably missing requires a genuinely EXACT frame: a
                # checked-island frame (non-strict provenance) admits
                # runtime extras, so absence there is value-dependent —
                # and upgrading such a frame is exactly what
                # validate-narrowing is FOR (the runtime check is the
                # user's justification).
                if (
                    declared_spec.required
                    and not allow_missing
                    and arg_type.lacks(col_name)
                    and arg_type.nonstrict_schema is None
                ):
                    self.errors.append(
                        f"validate: argument is provably missing column "
                        f"'{col_name}' ({declared_spec.dtype}) required by schema "
                        f"'{schema_name}' — SchemaError on every call"
                    )
                continue
            if not arg_spec.required:
                continue  # presence is value-dependent
            # Nullability is NOT part of the proof (issue #92): pandera's
            # nullable check is VALUE-based — a Nullable-typed column with
            # no actual nulls passes a non-nullable schema, and validating
            # a post-join nullable into a non-null schema is exactly the
            # narrowing assertion pplw-unbacked-narrowing prescribes. Compare base dtypes;
            # a base conflict (e.g. Int64 into a Utf8 schema, coerce off)
            # stays a proof.
            arg_base = (
                arg_spec.dtype.inner if isinstance(arg_spec.dtype, Nullable) else arg_spec.dtype
            )
            if _is_column_subtype(arg_base, declared_spec.dtype):
                continue
            if declared.coerce and _is_coercible_difference(arg_base, declared_spec.dtype):
                continue
            self.errors.append(
                f"validate: argument column '{col_name}' has type {arg_spec.dtype} "
                f"but schema '{schema_name}' declares {declared_spec.dtype} — "
                f"SchemaError on every call"
            )
        if declared.strict and not allow_extras:
            for col_name, arg_spec in arg_type.columns.items():
                if col_name not in declared.columns and arg_spec.required:
                    self.errors.append(
                        f"validate: argument has extra column '{col_name}' "
                        f"({arg_spec.dtype}) but schema '{schema_name}' is strict — "
                        f"SchemaError on every call"
                    )

    def _patito_validate_flags(self, call: ast.Call, schema_name: str) -> frozenset[str]:
        """Names of the patito-only ``validate`` kwargs set to ``True`` (issue #150).

        ``patito.Model.validate`` accepts ``allow_superfluous_columns``,
        ``drop_superfluous_columns`` and ``allow_missing_columns``, each of which
        relaxes the default strict/complete semantics. Empty for a non-Patito
        schema — Pandera's ``validate`` has no such arguments, so honouring them
        would be unsound there.
        """
        schema = self.schema_registry.get(schema_name)
        if schema is None or schema.dialect != "patito":
            return frozenset()
        return frozenset(
            kw.arg
            for kw in call.keywords
            if kw.arg in _PATITO_VALIDATE_FLAGS
            and isinstance(kw.value, ast.Constant)
            and kw.value.value is True
        )

    def _validate_opens_extras(self, call: ast.Call, schema_name: str) -> bool:
        """True for ``PatitoModel.validate(df, allow_superfluous_columns=True)``.

        Patito models are strict by default, but that validate kwarg passes the
        input's extra columns THROUGH (probed, ADR-0010 #4), so the
        narrowed/result frame must be OPEN — otherwise a later access of a
        passed-through extra would be a false ``pple-column-not-found``
        (ADR-0009). ``drop_superfluous_columns`` removes them, so the closed
        default is already correct there. Scoped to Patito schemas (the kwarg
        is patito.validate's; Pandera has no such argument).
        """
        return "allow_superfluous_columns" in self._patito_validate_flags(call, schema_name)

    def _infer_validate_call(self, node: ast.Call) -> FrameType | None:
        """Resolve ``Schema.validate(df_or_lf)`` to the schema's FrameType.

        ``Schema.validate`` is eager/lazy-polymorphic, so the result inherits
        the laziness of the argument it was called on.
        """
        if not isinstance(node.func, ast.Attribute):
            return None
        schema_node = node.func.value
        if not isinstance(schema_node, ast.Name):
            return None
        # Validate RESULTS of non-strict schemas bind open (issue #88) —
        # the input's extras provably flow through.
        ft = self.schema_registry.validate_result_frame(schema_node.id)
        if ft is not None:
            self._note_schema_use(schema_node.id)
            if self._validate_opens_extras(node, schema_node.id):
                ft.rest = RowVar(schema_node.id)
        if ft is None or not node.args:
            return ft
        # The validation retypes the result to the schema — exactly the
        # repair pplw-unmodeled-method recommends — so a pplw-unmodeled-method emitted while analyzing the
        # wrapped argument (``Schema.validate(df.interpolate())``) is
        # retracted: the frame-level analog of the expression-level cast
        # retraction (backlog N-3). A warning fired on an EARLIER statement
        # stands — between that call and this validate the variable really
        # was untracked.
        warnings_before_arg = len(self.warnings)
        arg_type = self._infer_expr_type(node.args[0])
        self.warnings[warnings_before_arg:] = [
            w
            for w in self.warnings[warnings_before_arg:]
            if not w.startswith(f"[{UNMODELED_METHOD}]")
        ]
        flags = self._patito_validate_flags(node, schema_node.id)
        declared = self.schema_registry.to_frame_type(schema_node.id)
        if declared is not None:
            self._check_validate_argument(schema_node.id, declared, arg_type, flags)
        if arg_type is not None:
            ft.is_lazy = arg_type.is_lazy
        # ``allow_missing_columns=True``: a passing validate does NOT prove the
        # schema's missing columns exist, so it cannot narrow the result to the
        # full schema shape (issue #150). Fall back to the argument's own type
        # (the validated columns keep whatever they already carried).
        if "allow_missing_columns" in flags:
            return arg_type
        return ft

    def _infer_pipe_call(
        self,
        node: ast.Call,
        receiver_type: FrameType | None = None,
    ) -> FrameType | None:
        """Resolve ``df.pipe(callable, *args, **kwargs)``.

        Recognised forms:
        - ``df.pipe(Schema.validate)`` → that schema's FrameType.
        - ``df.pipe(my_helper, ...)`` → if ``my_helper`` is in the registry,
          we treat the call like ``my_helper(df, *args, **kwargs)`` and
          delegate to the same inference path used by direct calls.
        - Anything else (``df.pipe(lambda d: ...)`` / ``df.pipe(some_import)``
          where the callable isn't analysable) → emit ``pplw-unresolved-pipe`` and return
          ``None`` so the caller falls back to identity.
        """
        if not node.args:
            return None
        callable_arg = node.args[0]

        # 1) Schema.validate — preserves laziness of the piped-in receiver
        if isinstance(callable_arg, ast.Attribute) and callable_arg.attr == "validate":
            if isinstance(callable_arg.value, ast.Name):
                # Non-strict validate results bind open (issue #88).
                ft = self.schema_registry.validate_result_frame(callable_arg.value.id)
                if ft is not None:
                    self._note_schema_use(callable_arg.value.id)
                    declared = self.schema_registry.to_frame_type(callable_arg.value.id)
                    if declared is not None:
                        self._check_validate_argument(
                            callable_arg.value.id, declared, receiver_type
                        )
                if ft is not None and receiver_type is not None:
                    ft.is_lazy = receiver_type.is_lazy
                return ft

        # 2) registry helper — synthesise a function call
        if isinstance(callable_arg, ast.Name):
            func_info = self.registry.get(callable_arg.id)
            if func_info is not None:
                synthesized = ast.Call(
                    func=ast.Name(id=callable_arg.id, ctx=ast.Load()),
                    args=[node.func.value, *node.args[1:]]  # type: ignore[union-attr]
                    if isinstance(node.func, ast.Attribute)
                    else list(node.args[1:]),
                    keywords=list(node.keywords),
                )
                ast.copy_location(synthesized, node)
                ast.copy_location(synthesized.func, node)
                return self._infer_function_call_type(synthesized)
            # Unknown name — likely an external import. Warn.
            self.warnings.append(
                tag(
                    UNRESOLVED_PIPE,
                    f"pipe: callable '{callable_arg.id}' is not annotated or not "
                    f"in this module; treating as identity. To make polypolarism "
                    f"check it, define '{callable_arg.id}' here with a "
                    f"DataFrame[Schema] return annotation, or call it directly.",
                )
            )
            return receiver_type

        # 3) lambda / arbitrary expression — uninferable.
        if isinstance(callable_arg, ast.Lambda):
            self.warnings.append(
                tag(
                    UNTYPED_CALLABLE,
                    "pipe: a lambda was passed as the callable; polypolarism cannot "
                    "infer its return type. Promote the lambda to a top-level "
                    "function with a DataFrame[Schema] return annotation.",
                )
            )
            return receiver_type

        return None

    def _infer_function_call_type(self, node: ast.Call) -> FrameType | None:
        """Infer type of a function call like helper(df)."""
        if not isinstance(node.func, ast.Name):
            return None

        func_name = node.func.id
        func_info = self.registry.get(func_name)

        if func_info is None:
            # Unknown function — likely imported from another module. We can't
            # walk its body, so the return type is uninferable. Warn the user
            # so they know the downstream type tracking will be lost here.
            args_with_frame = any(self._infer_expr_type(arg) is not None for arg in node.args)
            if args_with_frame:
                self.warnings.append(
                    tag(
                        UNKNOWN_FUNCTION,
                        f"call to '{func_name}': function isn't defined in this "
                        f"module so polypolarism cannot infer its return type. "
                        f"Define '{func_name}' here with a DataFrame[Schema] "
                        f"return annotation, or inline the transformation.",
                    )
                )
            return None

        # Infer argument types
        arg_types: list[FrameType | None] = []
        for arg in node.args:
            arg_type = self._infer_expr_type(arg)
            arg_types.append(arg_type)

        # If function has a signature, use declared return type and check args
        if func_info.signature is not None:
            sig = func_info.signature
            # Check argument types against parameters
            for idx, arg_type in enumerate(arg_types):
                if arg_type is None:
                    continue
                param_info = sig.get_param_by_position(idx)
                if param_info is None:
                    continue
                param_name, expected_type = param_info
                # Eager/lazy must match — can't pass a LazyFrame where a
                # DataFrame is expected (and vice versa).
                if arg_type.is_lazy != expected_type.is_lazy:
                    expected_kind = "LazyFrame" if expected_type.is_lazy else "DataFrame"
                    actual_kind = "LazyFrame" if arg_type.is_lazy else "DataFrame"
                    fix = (
                        ".collect() the LazyFrame first"
                        if arg_type.is_lazy
                        else ".lazy() the DataFrame first"
                    )
                    self.errors.append(
                        tag(
                            EAGER_LAZY_MISMATCH,
                            f"Argument '{param_name}' expected {expected_kind}[...] "
                            f"but got {actual_kind}[...]; {fix}.",
                        )
                    )
                if not _is_frame_subtype(arg_type, expected_type):
                    # Deferred import — see _is_frame_subtype.
                    from polypolarism.checker import _is_coercible_difference

                    # Generate detailed error
                    for col_name, expected_col_spec in expected_type.columns.items():
                        if col_name not in arg_type.columns:
                            # Mirror _is_frame_subtype: only PROVABLE
                            # absence (closed frame / negative knowledge)
                            # is reportable — an open frame's unpinned
                            # column may exist among the extras.
                            if expected_col_spec.required and arg_type.lacks(col_name):
                                self.errors.append(
                                    f"Argument '{param_name}' is missing column '{col_name}'"
                                )
                        else:
                            actual_col_dtype = arg_type.columns[col_name].dtype
                            expected_col_dtype = expected_col_spec.dtype
                            if _is_column_subtype(actual_col_dtype, expected_col_dtype):
                                continue
                            # Mirror _is_frame_subtype: coercible dtype
                            # differences are not errors under coerce.
                            if expected_type.coerce and _is_coercible_difference(
                                actual_col_dtype, expected_col_dtype
                            ):
                                continue
                            self.errors.append(
                                f"Argument '{param_name}' column '{col_name}' has type "
                                f"{actual_col_dtype} but expected {expected_col_dtype}"
                            )
                    # Strict parameter schemas reject undeclared columns at
                    # runtime (issue #82) — a REQUIRED pinned extra is
                    # provable even on an open argument frame. Optional
                    # (required=False) columns MAY be absent (issue #84) and
                    # unknown open-frame extras are unenumerable — both stay
                    # lenient (not provable).
                    if expected_type.strict:
                        for col_name, actual_spec in arg_type.columns.items():
                            if col_name not in expected_type.columns and actual_spec.required:
                                self.errors.append(
                                    f"Argument '{param_name}' has extra column "
                                    f"'{col_name}' ({actual_spec.dtype}) but the "
                                    f"parameter schema is strict"
                                )
            result = _call_result_frame(sig.return_type, func_name)
            # Issue #112: an IMPORTED @rowpoly helper's preservation (pple-rowpoly-not-preserved)
            # is only checked in its own file. We established it at
            # registration (FunctionInfo.rowpoly_preservation); a non-empty
            # result means the body provably drops the row variable (or its
            # schema didn't resolve cross-module). Threading would then claim
            # caller extras the helper deletes at runtime — a soundness false
            # negative. Refuse to thread (degrade to today's non-rowpoly
            # result) and surface pplw-rowpoly-not-threaded so the caller isn't silent. A
            # genuinely-preserving import (empty list) still threads precisely.
            if (
                func_info.imported
                and func_info.rowpoly_preservation
                and (sig.param_row_vars or sig.row_var is not None)
            ):
                self.warnings.append(
                    tag(
                        ROWPOLY_NOT_THREADED,
                        f"call to imported @rowpoly helper '{func_name}': it does not "
                        f"provably preserve its row variable across modules, so its "
                        f"caller extras are NOT threaded (downstream references to "
                        f"those columns are not tracked). Analyze the helper's own "
                        f"module to see the pple-rowpoly-not-preserved reason and fix the helper.",
                    )
                )
                return result
            # Row polymorphism: a @rowpoly helper preserves the caller's extra
            # columns into the result with their real dtypes. Tier 3 (positional
            # ``@rowpoly("R")``) threads every frame parameter; Tier 5
            # (``@rowpoly(a="R1", b="R2")``) threads only the named parameters.
            if result is not None:
                if sig.param_row_vars:
                    result = _thread_row_poly_extras(
                        sig, arg_types, result, only_params=set(sig.param_row_vars)
                    )
                elif sig.row_var is not None and len(sig.parameters) == 1:
                    # Positional @rowpoly("R") binds the single frame parameter
                    # — the only case Tier 4 preservation-checks. A multi-frame
                    # positional helper is NOT checked, so it must NOT thread
                    # either (else it would precisely claim extras the body may
                    # drop); such helpers must use the keyword form to opt in.
                    result = _thread_row_poly_extras(sig, arg_types, result)
            return result

        # Untyped function - analyze body with propagated argument types
        return self._analyze_untyped_function(func_info, arg_types)

    def _analyze_untyped_function(
        self, func_info: FunctionInfo, arg_types: list[FrameType | None]
    ) -> FrameType | None:
        """Analyze an untyped function body with propagated argument types."""
        # Create cache key from argument types
        cache_key = tuple(tuple(sorted(t.columns.items())) if t else None for t in arg_types)
        if cache_key in func_info.inferred_returns:
            return func_info.inferred_returns[cache_key]

        # Recursion guard: a directly or mutually recursive untyped helper
        # would otherwise re-enter its own body forever (the result cache is
        # only populated AFTER analysis). A recursive return type can't be
        # recovered by inlining anyway, so leave it uninferable (None).
        if func_info.name in self.registry.analyzing:
            return None
        self.registry.analyzing.add(func_info.name)
        try:
            # Build input types from function parameters and provided arg types
            input_types: dict[str, FrameType] = {}
            func_node = func_info.node
            for idx, arg in enumerate(func_node.args.args):
                if idx < len(arg_types):
                    arg_type = arg_types[idx]
                    if arg_type is not None:
                        input_types[arg.arg] = arg_type

            # Analyze the function body — warnings bubble up to the calling
            # body analyzer so the user sees them on the outer function.
            errors: list[str] = []
            body_analyzer = FunctionBodyAnalyzer(
                input_types,
                errors,
                self.registry,
                self.schema_registry,
                warnings=self.warnings,
                module_consts=self.module_consts,
            )
            for stmt in func_node.body:
                body_analyzer.visit(stmt)
        finally:
            self.registry.analyzing.discard(func_info.name)

        # Cache and return the result
        result = body_analyzer.return_type
        if result is not None:
            func_info.inferred_returns[cache_key] = result
        return result

    def _infer_join_call(self, left_type: FrameType, node: ast.Call) -> FrameType | None:
        """Infer type of .join() call."""
        # Extract right frame
        if not node.args:
            return None
        right_expr = node.args[0]
        right_type = self._infer_expr_type(right_expr)
        if not right_type:
            return None

        # Extract keyword arguments. Key columns may be a string literal,
        # a list/tuple of strings, or a name bound to such a constant.
        on: str | list[str] | None = None
        left_on: str | list[str] | None = None
        right_on: str | list[str] | None = None
        how: str = "inner"
        suffix: str = "_right"
        coalesce: bool | None = None

        for kw in node.keywords:
            if kw.arg in ("on", "left_on", "right_on"):
                keys: str | list[str] | None = self._const_str(kw.value)
                if keys is None:
                    keys = self._const_str_list(kw.value)
                if keys is None:
                    continue
                if kw.arg == "on":
                    on = keys
                elif kw.arg == "left_on":
                    left_on = keys
                else:
                    right_on = keys
            elif kw.arg == "how":
                cand = self._const_str(kw.value)
                if cand is not None:
                    how = cand
            elif kw.arg == "suffix":
                cand = self._const_str(kw.value)
                if cand is not None:
                    suffix = cand
            elif kw.arg == "coalesce":
                # Only a literal True/False is honored; anything dynamic
                # falls back to the how-specific polars default (None).
                if isinstance(kw.value, ast.Constant) and isinstance(kw.value.value, bool):
                    coalesce = kw.value.value

        if how in ("inner", "left", "right", "full", "cross", "semi", "anti"):
            valid_how: JoinHow = how
        else:
            return None

        try:
            return infer_join(
                left_type,
                right_type,
                on=on,
                left_on=left_on,
                right_on=right_on,
                how=valid_how,
                suffix=suffix,
                coalesce=coalesce,
            )
        except JoinError as e:
            self.errors.append(tag(JOIN_KEY, str(e)))
            return None

    def _infer_join_asof_call(self, left_type: FrameType, node: ast.Call) -> FrameType | None:
        """``df.join_asof(other, ...)`` — same column shape as a left join."""
        if not node.args:
            return None
        right_expr = node.args[0]
        right_type = self._infer_expr_type(right_expr)
        if not right_type:
            return None
        on: str | None = None
        left_on: str | None = None
        right_on: str | None = None
        suffix: str = "_right"
        for kw in node.keywords:
            cand = self._const_str(kw.value)
            if cand is None:
                continue
            if kw.arg == "on":
                on = cand
            elif kw.arg == "left_on":
                left_on = cand
            elif kw.arg == "right_on":
                right_on = cand
            elif kw.arg == "suffix":
                suffix = cand
        try:
            # join_asof coalesces the key only when ``on`` names both sides:
            # differently-named left_on/right_on keys are both kept.
            return infer_join(
                left_type,
                right_type,
                on=on,
                left_on=left_on,
                right_on=right_on,
                how="left",
                suffix=suffix,
                coalesce=on is not None,
            )
        except JoinError as e:
            self.errors.append(tag(JOIN_KEY, str(e)))
            return None

    def _infer_groupby_shorthand(
        self, groupby_call: ast.Call, node: ast.Call, method: str
    ) -> FrameType | None:
        """``group_by(...).<method>(...)`` shorthands (issue #169).

        polars implements each as ``agg(pl.all().<method>(...))`` over the
        non-key columns, keys first (probed, polars 1.41.2 and 2.2.0, eager
        and lazy). Modeled by synthesizing that ``agg`` call with one
        ``pl.col(c).<method>(...)`` per non-key column and reusing
        ``_infer_agg_call`` — so per-function inference, profile cells
        (Boolean quantile, grouped temporal sum) and pple-groupby errors
        apply unchanged. Exceptions: ``len`` / ``count`` (1.x) yield one
        UInt32 column named ``name=`` / ``"len"`` / ``"count"``; ``all``
        collects lists (bare ``pl.col``); ``head`` / ``tail`` keep every
        column's spec. An open input stays open: its unknown extras are
        aggregated too.
        """
        frame_expr = groupby_call.func.value  # type: ignore[attr-defined]
        input_frame = self._infer_expr_type(frame_expr)
        if input_frame is None:
            return None
        keys, complete = self._groupby_key_names(groupby_call)
        if not complete:
            self.warnings.append(_unmodeled_method_warning(f"group_by(...).{method}()", frame=True))
            return None
        if method in ("head", "tail"):
            try:
                result = infer_groupby_result(input_frame, keys, [])
            except GroupByTypeError as e:
                self.errors.append(tag(GROUPBY, str(e)))
                return None
            for name, spec in input_frame.columns.items():
                if name not in keys:
                    result.columns[name] = spec
        else:

            def pl_call(fn: str, args: list[ast.expr]) -> ast.Call:
                return ast.Call(
                    func=ast.Attribute(value=ast.Name(id="pl", ctx=ast.Load()), attr=fn),
                    args=args,
                    keywords=[],
                )

            exprs: list[ast.expr] = []
            if method in ("len", "count"):
                name_arg = _call_arg(node, position=0, name="name")
                out_name = (self._const_str(name_arg) if name_arg is not None else None) or method
                alias = ast.Attribute(value=pl_call("len", []), attr="alias", ctx=ast.Load())
                exprs.append(ast.Call(func=alias, args=[ast.Constant(out_name)], keywords=[]))
            else:
                for name in input_frame.columns:
                    if name in keys:
                        continue
                    col = pl_call("col", [ast.Constant(name)])
                    if method == "all":
                        exprs.append(col)
                    else:
                        exprs.append(
                            ast.Call(
                                func=ast.Attribute(value=col, attr=method, ctx=ast.Load()),
                                args=list(node.args),
                                keywords=list(node.keywords),
                            )
                        )
            synth = ast.Call(
                func=ast.Attribute(value=groupby_call, attr="agg", ctx=ast.Load()),
                args=exprs,
                keywords=[],
            )
            for expr in exprs:
                ast.copy_location(expr, node)
            ast.fix_missing_locations(ast.copy_location(synth, node))
            agg_result = self._infer_agg_call(groupby_call, synth)
            if agg_result is None:
                return None
            result = agg_result
        if input_frame.rest is not None and method not in ("len", "count"):
            result.rest = input_frame.rest
        return _lazy_like(result, input_frame)

    def _groupby_key_names(self, groupby_call: ast.Call) -> tuple[list[str], bool]:
        """``group_by(...)`` key names and whether EVERY key resolved.

        Keys: positional strings, list/tuple of strings (or names bound to
        such constants), and ``pl.col("a")`` / ``pl.col("a", "b")`` (issue
        #169). An expression key (``pl.col("a") + 1``) or a ``**kwargs`` /
        named-expression key leaves the key set incomplete.
        """
        keys: list[str] = []
        complete = not groupby_call.keywords
        for arg in groupby_call.args:
            single = self._const_str(arg)
            if single is not None:
                keys.append(single)
                continue
            multi = self._const_str_list(arg)
            if multi is None:
                multi = self._resolve_plural_col(arg)
            if multi is None and isinstance(arg, ast.Call) and len(arg.args) == 1:
                col_name = _str_constant(arg.args[0])
                if (
                    col_name is not None
                    and isinstance(arg.func, ast.Attribute)
                    and arg.func.attr == "col"
                    and isinstance(arg.func.value, ast.Name)
                    and arg.func.value.id == "pl"
                    and not arg.keywords
                ):
                    multi = [col_name]
            if multi is None:
                complete = False
                continue
            keys.extend(multi)
        return keys, complete and bool(keys)

    def _infer_agg_call(self, groupby_receiver: ast.expr, node: ast.Call) -> FrameType | None:
        """Infer type of .group_by(...).agg(...) / .group_by_dynamic(...).agg(...) /
        .rolling(...).agg(...) calls.

        For the time-window variants the first positional or ``index_column``
        keyword argument is the index column and is treated like a group key.
        """
        # groupby_receiver should be a Call to one of the supported groupers.
        if not isinstance(groupby_receiver, ast.Call):
            return None
        if not isinstance(groupby_receiver.func, ast.Attribute):
            return None
        grouper = groupby_receiver.func.attr
        if grouper not in ("group_by", "group_by_dynamic", "rolling"):
            return None

        # Get the DataFrame being grouped
        df_expr = groupby_receiver.func.value
        input_frame = self._infer_expr_type(df_expr)
        if not input_frame:
            return None

        # Extract group keys
        keys: list[str] = []
        if grouper == "group_by":
            # ``group_by("a")`` / ``group_by("a", "b")`` / ``group_by(["a",
            # "b"])`` / ``group_by(pl.col("a"))`` are all equivalent in polars.
            keys, _ = self._groupby_key_names(groupby_receiver)
        else:
            # group_by_dynamic / rolling: first positional / ``index_column`` is the time axis.
            index_col: str | None = None
            if groupby_receiver.args:
                index_col = self._const_str(groupby_receiver.args[0])
            for kw in groupby_receiver.keywords:
                if kw.arg == "index_column":
                    cand = self._const_str(kw.value)
                    if cand is not None:
                        index_col = cand
                if kw.arg == "by" or kw.arg == "group_by":
                    extra = self._const_str_list(kw.value)
                    single = self._const_str(kw.value)
                    if extra is not None:
                        keys.extend(extra)
                    elif single is not None:
                        keys.append(single)
            if index_col is not None:
                keys.insert(0, index_col)

        # Extract aggregation expressions
        expr_analyzer = ExpressionAnalyzer(
            input_frame,
            warnings=self.warnings,
            registry=self.registry,
            int_consts=self._int_consts(),
            schema_registry=self.schema_registry,
            param_relax_info=self.param_relax_info,
        )
        agg_exprs: list[AggExpr] = []
        # Per-output producing-expression spans (issue #110): the agg keyword
        # value / positional ``.alias`` expression. Stamped onto the result
        # frame so a return-type mismatch points at ``agg(name=<expr>)``.
        column_spans: dict[str, Span] = {}
        for arg in node.args:
            # A plural ``pl.col`` inside an aggregation expression produces
            # one output per column (issue #42): ``agg(pl.col("a", "b").sum())``
            # yields columns ``a`` and ``b``. Analyze one clone per name.
            for expr in self._expand_plural_expr(arg) or [arg]:
                agg_expr = expr_analyzer.analyze_agg_expr(expr)
                if agg_expr:
                    agg_exprs.append(agg_expr)
                    # A positional ``<expr>.alias("name")`` names the output —
                    # stamp the whole expression (covered op; #110).
                    if agg_expr.alias is not None and arg is expr:
                        column_spans.setdefault(agg_expr.alias, Span.from_node(arg))

        # Kwarg-form ``agg(name=expr)`` — polars uses the kwarg name as the
        # output column. It overrides any ``.alias(...)`` buried in the
        # value, matching polars' own behaviour.
        for kw in node.keywords:
            if kw.arg is None:
                continue
            agg_expr = expr_analyzer.analyze_agg_expr(kw.value)
            if agg_expr:
                agg_expr.alias = kw.arg
                agg_exprs.append(agg_expr)
            else:
                # Un-inferable aggregation expression — the output column
                # still exists at runtime, so register it as Unknown
                # (issue #8). Expression-level column errors are collected
                # separately via the expression analyser.
                agg_exprs.append(
                    AggExpr(column=kw.arg, function=None, alias=kw.arg, dtype=Unknown())
                )
            # The kwarg name wins over any buried alias; stamp the value.
            column_spans[kw.arg] = Span.from_node(kw.value)

        self.errors.extend(expr_analyzer.errors)

        try:
            for agg_expr in agg_exprs:
                if agg_expr.function is not None and agg_expr.dtype is None:
                    direct_col_type = input_frame.get_column_type(agg_expr.column)
                    if direct_col_type is not None and grouped_agg_always_null(
                        agg_expr.function, direct_col_type
                    ):
                        self.warnings.append(
                            _all_null_agg_warning(agg_expr.function, direct_col_type)
                        )
            result = infer_groupby_result(input_frame, keys, agg_exprs)
            # ``group_by_dynamic(include_boundaries=True)`` prepends
            # ``_lower_boundary`` / ``_upper_boundary`` columns of the index
            # column's dtype (non-null), probed on polars 1.41.2 (issue #141).
            if (
                grouper == "group_by_dynamic"
                and index_col is not None
                and any(
                    kw.arg == "include_boundaries"
                    and isinstance(kw.value, ast.Constant)
                    and kw.value.value is True
                    for kw in groupby_receiver.keywords
                )
            ):
                idx_dtype = input_frame.get_column_type(index_col)
                if idx_dtype is not None:
                    bound = idx_dtype.inner if isinstance(idx_dtype, Nullable) else idx_dtype
                    result.columns = {
                        "_lower_boundary": ColumnSpec(dtype=bound),
                        "_upper_boundary": ColumnSpec(dtype=bound),
                        **result.columns,
                    }
            # Stamp only the columns we actually produced spans for; keys and
            # unstamped outputs fall back to the return line (#110).
            for name, span in column_spans.items():
                if name in result.columns:
                    result.column_spans[name] = span
            return result
        except GroupByTypeError as e:
            self.errors.append(tag(GROUPBY, str(e)))
            return None

    def _resolve_plural_col(self, node: ast.expr) -> list[str] | None:
        """Detect ``pl.col("a", "b", ...)`` with multiple positional args.

        Single-arg calls return ``None`` so they keep using the regular
        ``analyze_select_expr`` path. Multi-arg or list-arg fans out to a
        list of names, matching the polars semantics.
        """
        if not isinstance(node, ast.Call):
            return None
        if not isinstance(node.func, ast.Attribute):
            return None
        if node.func.attr != "col":
            return None
        if not (isinstance(node.func.value, ast.Name) and node.func.value.id == "pl"):
            return None
        if len(node.args) <= 1:
            # Single arg can still be a list literal: ``pl.col(["a","b"])``.
            if len(node.args) == 1:
                multi = _str_list_or_tuple(node.args[0])
                if multi is not None and len(multi) >= 2:
                    return multi
            return None
        names: list[str] = []
        for a in node.args:
            s = _str_constant(a)
            if s is None:
                return None
            names.append(s)
        return names

    def _expand_plural_expr(self, arg: ast.expr) -> list[ast.expr] | None:
        """Expand an expression containing exactly one nested plural ``pl.col``.

        polars runs ``select(pl.col("a", "b") * 10)`` once per column
        (issue #42) — model that by returning one deep copy of ``arg`` per
        name, with the plural node swapped for single-name ``pl.col(name)``.
        Each clone then flows through the unchanged single-expression path,
        so output names follow each column (polars keeps per-column names
        through elementwise ops; probed on 1.41.2).

        Returns ``None`` when the tree contains zero plural nodes (regular
        path) or two-plus (polars' pairwise semantics there are out of
        scope — stay silent). The bare-plural fast path in the callers
        consumes ``pl.col("a", "b")`` arguments before this runs, so the
        plural node is usually nested; a bare plural reaching here (the
        ``agg`` loop has no fast path) expands to bare ``pl.col(name)``.
        """
        walked = list(ast.walk(arg))
        found: list[tuple[ast.AST, list[str]]] = []
        for sub in walked:
            if isinstance(sub, ast.expr):
                names = self._resolve_plural_col(sub)
                if names is not None:
                    found.append((sub, names))
        if len(found) != 1:
            return None
        target, names = found[0]
        return self._clone_per_column(arg, target, names)

    def _expand_selector_chain(
        self, arg: ast.expr, input_frame: FrameType
    ) -> list[ast.expr] | None:
        """Expand a method chain ROOTED at a multi-column selector (issue #56).

        polars runs ``select(pl.all().name.prefix("p_"))`` /
        ``select(cs.numeric().sum())`` once per selected column — model
        that by cloning the chain per column with the selector swapped for
        single-name ``pl.col(name)``, exactly like the plural-``pl.col``
        expansion. Only the receiver spine is walked: a selector in
        ARGUMENT position (``.over(cs.by_name("g"))``, ``pl.struct(cs.*)``)
        is a column-set argument, not a per-column fan-out, and must NOT
        expand the surrounding expression. Bare selector args never reach
        this helper (the callers' fast paths consume them first).
        """
        node: ast.expr = arg
        while True:
            nxt: ast.expr | None = None
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
                nxt = node.func.value
            elif isinstance(node, ast.Attribute):
                nxt = node.value
            if nxt is None:
                return None
            names = _resolve_selector(nxt, input_frame)
            if names is not None:
                return self._clone_per_column(arg, nxt, names)
            node = nxt

    @staticmethod
    def _clone_per_column(arg: ast.expr, target: ast.AST, names: list[str]) -> list[ast.expr]:
        """One deep copy of ``arg`` per column name, with ``target`` (a node
        of ``arg``, matched by identity) swapped for ``pl.col(name)``."""
        walked = list(ast.walk(arg))
        target_idx = next(i for i, sub in enumerate(walked) if sub is target)
        clones: list[ast.expr] = []
        for name in names:
            clone = copy.deepcopy(arg)
            # ``ast.walk`` order is structural, so the clone's walk list
            # lines up index-for-index with the original's.
            clone_target = list(ast.walk(clone))[target_idx]
            replacement = ast.Call(
                func=ast.Attribute(
                    value=ast.Name(id="pl", ctx=ast.Load()), attr="col", ctx=ast.Load()
                ),
                args=[ast.Constant(value=name)],
                keywords=[],
            )
            ast.copy_location(replacement, clone_target)
            ast.fix_missing_locations(replacement)
            expanded = _ReplaceNode(clone_target, replacement).visit(clone)
            assert isinstance(expanded, ast.expr)
            clones.append(expanded)
        return clones

    def _register_string_selection(
        self,
        name: str,
        input_frame: FrameType,
        result_columns: dict[str, DataType],
        output_name: str | None = None,
    ) -> str | None:
        """Resolve a bare string column name in ``select`` — equivalent to
        ``pl.col(name)``. Missing names error on closed frames (pple-column-not-found);
        on an open frame the column may exist among the unknown extras,
        so it is selected as ``Unknown``.

        ``output_name`` overrides the result column name for the kwarg
        form: ``select(x="a")`` selects column ``a`` under the name ``x``.

        Returns the output column name actually registered, or ``None``
        when the name was missing on a closed frame (pple-column-not-found emitted)."""
        spec = input_frame.columns.get(name)
        if spec is not None:
            result_columns[output_name or name] = spec.dtype
            return output_name or name
        if input_frame.rest is not None:
            if name in input_frame.absent:
                # Negative knowledge (issue #78): removed by an earlier
                # drop/rename — a guaranteed runtime miss.
                self.errors.append(
                    tag(
                        COLUMN_NOT_FOUND,
                        f"Column '{name}' not found — it was removed earlier "
                        f"in this chain (drop/rename)",
                    )
                )
                return None
            if input_frame.nonstrict_schema is not None:
                # OPEN ISLAND (issues #83/#88): undeclared lookups stay
                # flagged even though the rest keeps subtyping lenient.
                self.errors.append(
                    _missing_column_tagged(
                        input_frame, name, self.schema_registry, self.param_relax_info
                    )
                )
                return None
            # Backward narrowing (ADR-0006 amendment): the assumption
            # "this select succeeded" pins the column INTO the open frame
            # — object identity carries the positive knowledge to every
            # later statement reading the same frame.
            input_frame.columns[name] = ColumnSpec(dtype=Unknown())
            result_columns[output_name or name] = Unknown()
            return output_name or name
        self.errors.append(
            _missing_column_tagged(input_frame, name, self.schema_registry, self.param_relax_info)
        )
        return None

    def _track_output_name(self, name: str, seen: set[str], call_name: str) -> None:
        """Record one output column produced by a ``select`` / ``with_columns``
        call; a repeated name WITHIN the same call is a guaranteed runtime
        duplicate-name error (issue #36). ``with_columns`` overwriting a
        pre-existing input column is legal, so callers seed ``seen`` with
        only the names this call produced — never the input columns.
        """
        if name in seen:
            self.errors.append(
                tag(
                    DUPLICATE_COLUMN,
                    f"duplicate output column '{name}' in {call_name} — "
                    f"polars rejects duplicate output names at runtime; "
                    f"rename one with `.alias(...)`",
                )
            )
        else:
            seen.add(name)

    @staticmethod
    def _stamp_positional_alias_spans(node: ast.Call, column_spans: dict[str, Span]) -> None:
        """Stamp producing-expression spans for ``<expr>.alias("name")``
        positional arguments of a ``select`` / ``with_columns`` call (issue
        #110).

        Only a TOP-LEVEL trailing ``.alias("literal")`` is covered (the
        high-value case); the span is the whole positional expression so the
        editor underlines ``pl.col("a").sum().alias("b")``, not just the
        alias call. Other positional forms fall back to the return line. A
        kwarg-stamped name is not overwritten (kwargs win in polars).
        """
        for arg in _flatten_column_args(node.args):
            if not (isinstance(arg, ast.Call) and isinstance(arg.func, ast.Attribute)):
                continue
            if arg.func.attr != "alias" or not arg.args:
                continue
            name_node = arg.args[0]
            if isinstance(name_node, ast.Constant) and isinstance(name_node.value, str):
                column_spans.setdefault(name_node.value, Span.from_node(arg))

    def _infer_select_call(self, input_frame: FrameType, node: ast.Call) -> FrameType | None:
        """Infer type of .select() call."""
        expr_analyzer = ExpressionAnalyzer(
            input_frame,
            warnings=self.warnings,
            registry=self.registry,
            int_consts=self._int_consts(),
            schema_registry=self.schema_registry,
            param_relax_info=self.param_relax_info,
        )
        result_columns: dict[str, DataType] = {}
        # Per-column producing-expression spans (issue #110) — see
        # ``_infer_with_columns_call``.
        column_spans: dict[str, Span] = {}
        # Output names produced by THIS call — a repeat is a runtime
        # DuplicateError (issue #36). Registration keeps the last dtype.
        seen_outputs: set[str] = set()
        # A ``.name.*`` output whose result name is unknowable (issue #56)
        # exists at runtime under SOME name — opens the result frame.
        has_opaque_outputs = False

        # Expand list / tuple / starred-spread positional forms so a list of
        # expressions ``select([pl.col("a"), ...])`` is treated like the
        # varargs form ``select(pl.col("a"), ...)`` (issue #97).
        for arg in _flatten_column_args(node.args):
            sel = _resolve_selector(arg, input_frame)
            if sel is not None:
                # A selector on an OPEN frame can also match unknown extra
                # columns we cannot enumerate (ADR-0006) — the pinned
                # matches register normally but the result stays open.
                if input_frame.rest is not None:
                    has_opaque_outputs = True
                for c in sel:
                    spec = input_frame.columns.get(c)
                    if spec is not None:
                        result_columns[c] = spec.dtype
                        self._track_output_name(c, seen_outputs, "select")
                continue
            plural = self._resolve_plural_col(arg)
            if plural is not None:
                for c in plural:
                    spec = input_frame.columns.get(c)
                    if spec is None:
                        # On an open frame the column may exist among the
                        # unknown extras — select it as Unknown. An OPEN
                        # ISLAND (nonstrict provenance) keeps the lint.
                        if input_frame.rest is not None and input_frame.nonstrict_schema is None:
                            result_columns[c] = Unknown()
                            self._track_output_name(c, seen_outputs, "select")
                            continue
                        self.errors.append(
                            _missing_column_tagged(
                                input_frame, c, self.schema_registry, self.param_relax_info
                            )
                        )
                        continue
                    result_columns[c] = spec.dtype
                    self._track_output_name(c, seen_outputs, "select")
                continue
            # Bare string / list-of-strings column names — the most common
            # polars idiom: ``select("a", "b")`` / ``select(["a", "b"])``.
            # Constant-bound names (``KEY = "a"; select(KEY)``) resolve the
            # same way (issue #22); an unknown bare ``ast.Name`` is NOT a
            # constant and falls through to expression analysis (it could
            # be a frame variable).
            single = self._const_str(arg)
            if single is not None:
                registered = self._register_string_selection(single, input_frame, result_columns)
                if registered is not None:
                    self._track_output_name(registered, seen_outputs, "select")
                continue
            str_list = self._const_str_list(arg)
            if str_list is not None:
                for c in str_list:
                    registered = self._register_string_selection(c, input_frame, result_columns)
                    if registered is not None:
                        self._track_output_name(registered, seen_outputs, "select")
                continue
            # A plural ``pl.col`` nested inside an expression (issue #42) or
            # a method chain rooted at a selector (issue #56) runs the
            # expression once per column — analyze one clone per name
            # through the unchanged single-expression path.
            expanded = self._expand_plural_expr(arg)
            if expanded is None:
                expanded = self._expand_selector_chain(arg, input_frame)
            for expr in expanded if expanded is not None else [arg]:
                name, dtype = expr_analyzer.analyze_select_expr(expr)
                if name and dtype:
                    result_columns[name] = dtype
                    self._track_output_name(name, seen_outputs, "select")
                elif name:
                    # Named output whose dtype is uninferable — register it as
                    # Unknown so later references resolve (issue #8).
                    result_columns[name] = Unknown()
                    self._track_output_name(name, seen_outputs, "select")
                elif dtype is not None and (
                    _contains_name_accessor(expr) or _is_positional_selector(expr)
                ):
                    # A ``.name.*`` output whose name is unknowable (issue #56),
                    # or a positional selector ``pl.nth/first/last`` whose name
                    # depends on unpinned column order (issue #142): the column
                    # exists at runtime under some name — open the frame (a loud
                    # degrade) instead of losing it and hard-failing.
                    has_opaque_outputs = True

        # Kwarg form ``select(name=expr)`` — polars treats it as
        # ``expr.alias("name")``. Same for ``with_columns``. ``**{"name": expr}``
        # dict-unpacking expands to the same (issue #97).
        for kw in _expand_dict_kwargs(node.keywords):
            if kw.arg is None:
                continue
            # ``select(x="a")`` — a bare string in expression position is a
            # column reference (not a Utf8 literal), renamed to the kwarg.
            # Constant-bound names (``select(x=KEY)``) resolve too (#22).
            col_ref = self._const_str(kw.value)
            if col_ref is not None:
                registered = self._register_string_selection(
                    col_ref, input_frame, result_columns, output_name=kw.arg
                )
                if registered is not None:
                    column_spans[registered] = Span.from_node(kw.value)
                    self._track_output_name(registered, seen_outputs, "select")
                continue
            _, dtype = expr_analyzer.analyze_select_expr(kw.value)
            if dtype is not None:
                result_columns[kw.arg] = dtype
            else:
                result_columns[kw.arg] = Unknown()
            column_spans[kw.arg] = Span.from_node(kw.value)
            self._track_output_name(kw.arg, seen_outputs, "select")

        self.errors.extend(expr_analyzer.errors)

        # ``.alias("name")`` positional expressions (issue #110).
        self._stamp_positional_alias_spans(node, column_spans)

        if result_columns or has_opaque_outputs:
            # @rowpoly preservation (pple-rowpoly-not-preserved): a predicate-keyed select keeps
            # only the predicate's matches, so a caller extra (modeled by the
            # open ``rest`` OR by a skolem sentinel column) not matching it is
            # dropped — preservation is no longer provable. Sticky: carry a
            # prior drop forward.
            this_reduces = _reduction_drops_unknown_extras(node, "select")
            row_var_dropped = _row_var_may_be_dropped(input_frame) and (
                input_frame.row_var_dropped or this_reduces
            )
            return FrameType(
                columns=result_columns,
                rest=RowVar("name") if has_opaque_outputs else None,
                column_spans=column_spans,
                row_var_dropped=row_var_dropped,
                row_var_drop_node=_row_var_drop_node(input_frame, node, "select", this_reduces),
            )
        if not node.args and not node.keywords:
            # Documented zero-column ``df.select()`` — the result is the
            # provably empty (closed) frame (issue #142).
            return FrameType(columns={})
        return None

    def _infer_with_columns_call(self, input_frame: FrameType, node: ast.Call) -> FrameType | None:
        """Infer type of .with_columns() call."""
        # Start with all existing columns
        result_columns: dict[str, ColumnSpec | DataType] = dict(input_frame.columns)
        # Per-column producing-expression spans (issue #110): the keyword
        # value that built each named output. Used as the PRIMARY span of a
        # return-type mismatch so the editor points at ``b=<expr>`` rather
        # than the whole function. Only kwarg / ``.alias`` outputs are stamped
        # (covered ops; everything else falls back to the return line).
        column_spans: dict[str, Span] = {}

        expr_analyzer = ExpressionAnalyzer(
            input_frame,
            warnings=self.warnings,
            registry=self.registry,
            int_consts=self._int_consts(),
            schema_registry=self.schema_registry,
            param_relax_info=self.param_relax_info,
        )
        # Output names produced by THIS call — a repeat within the call is a
        # runtime duplicate-name error (issue #36). Collision with a
        # pre-existing input column is NOT an error (overwrite semantics),
        # so the set starts empty rather than seeded with the input columns.
        seen_outputs: set[str] = set()
        # A ``.name.*`` output whose result name is unknowable (issue #56)
        # exists at runtime under SOME name — opens the result frame.
        has_opaque_outputs = False

        # Expand list / tuple / starred-spread positional forms so they are
        # treated the same as the varargs form ``with_columns(e1, e2)`` (#97).
        for arg in _flatten_column_args(node.args):
            sel = _resolve_selector(arg, input_frame)
            if sel is not None:
                # cs.* selectors in with_columns are a no-op type-wise (re-include
                # existing columns) — but each re-included name is still an
                # output of this call for duplicate detection.
                for c in sel:
                    self._track_output_name(c, seen_outputs, "with_columns")
                continue
            plural = self._resolve_plural_col(arg)
            if plural is not None:
                # ``with_columns(pl.col("a", "b"))`` is equivalent to keeping
                # the existing columns; nothing to add. On an open frame a
                # missing name may exist among the unknown extras — no error.
                for c in plural:
                    if c not in input_frame.columns and input_frame.rest is None:
                        self.errors.append(
                            _missing_column_tagged(
                                input_frame, c, self.schema_registry, self.param_relax_info
                            )
                        )
                        continue
                    self._track_output_name(c, seen_outputs, "with_columns")
                continue
            # Bare string / list-of-strings — equivalent to ``pl.col(name)``,
            # a re-selection of existing columns. Validate existence (pple-column-not-found
            # on closed frames) but leave the schema unchanged. Constant-bound
            # names resolve the same way (issue #22); an unknown bare
            # ``ast.Name`` falls through to expression analysis.
            single = self._const_str(arg)
            str_list = self._const_str_list(arg)
            if single is not None or str_list is not None:
                names = [single] if single is not None else str_list
                assert names is not None
                for c in names:
                    if c not in input_frame.columns and input_frame.rest is None:
                        self.errors.append(
                            _missing_column_tagged(
                                input_frame, c, self.schema_registry, self.param_relax_info
                            )
                        )
                        continue
                    self._track_output_name(c, seen_outputs, "with_columns")
                continue
            # A plural ``pl.col`` nested inside an expression (issue #42) or
            # a method chain rooted at a selector (issue #56) runs the
            # expression once per column — analyze one clone per name
            # through the unchanged single-expression path.
            expanded = self._expand_plural_expr(arg)
            if expanded is None:
                expanded = self._expand_selector_chain(arg, input_frame)
            for expr in expanded if expanded is not None else [arg]:
                name, dtype = expr_analyzer.analyze_select_expr(expr)
                if name and dtype:
                    result_columns[name] = dtype
                    self._track_output_name(name, seen_outputs, "with_columns")
                elif name:
                    # Named output whose dtype is uninferable — register it as
                    # Unknown so later references resolve (issue #8).
                    result_columns[name] = Unknown()
                    self._track_output_name(name, seen_outputs, "with_columns")
                elif dtype is not None and (
                    _contains_name_accessor(expr) or _is_positional_selector(expr)
                ):
                    # A ``.name.*`` output whose name is unknowable (issue #56),
                    # or a positional selector ``pl.nth/first/last`` whose name
                    # depends on unpinned column order (issue #142): the column
                    # exists at runtime under some name — open the frame (a loud
                    # degrade) instead of losing it and hard-failing.
                    has_opaque_outputs = True

        # Kwarg form ``with_columns(name=expr)`` — polars treats it as
        # ``expr.alias("name")``. ``**{"name": expr}`` dict-unpacking expands
        # to the same (issue #97).
        for kw in _expand_dict_kwargs(node.keywords):
            if kw.arg is None:
                continue
            # ``with_columns(x="a")`` — a bare string in expression position
            # is a column reference (not a Utf8 literal), renamed to the kwarg.
            # Constant-bound names (``with_columns(x=KEY)``) resolve too (#22).
            col_ref = self._const_str(kw.value)
            if col_ref is not None:
                ref_spec = input_frame.columns.get(col_ref)
                if ref_spec is not None:
                    result_columns[kw.arg] = ref_spec.dtype
                elif input_frame.rest is not None:
                    result_columns[kw.arg] = Unknown()
                else:
                    self.errors.append(
                        _missing_column_tagged(
                            input_frame, col_ref, self.schema_registry, self.param_relax_info
                        )
                    )
                    continue
                column_spans[kw.arg] = Span.from_node(kw.value)
                self._track_output_name(kw.arg, seen_outputs, "with_columns")
                continue
            _, dtype = expr_analyzer.analyze_select_expr(kw.value)
            if dtype is not None:
                result_columns[kw.arg] = dtype
            else:
                result_columns[kw.arg] = Unknown()
            column_spans[kw.arg] = Span.from_node(kw.value)
            self._track_output_name(kw.arg, seen_outputs, "with_columns")

        self.errors.extend(expr_analyzer.errors)

        # Stamp ``.alias("name")`` outputs from positional expressions too
        # (issue #110): a trailing alias names the producing expression.
        self._stamp_positional_alias_spans(node, column_spans)

        return FrameType(
            columns=result_columns,
            strict=input_frame.strict,
            rest=input_frame.rest or (RowVar("name") if has_opaque_outputs else None),
            # The constructor subtracts pinned names, so columns this call
            # (re)introduced clear their absence marks (issue #78).
            absent=input_frame.absent,
            nonstrict_schema=input_frame.nonstrict_schema,
            schema_name=input_frame.schema_name,
            column_spans=column_spans,
        )

    # -- frame methods --------------------------------------------------

    def _collect_drop_targets(
        self, node: ast.Call, input_frame: FrameType | None = None
    ) -> list[str]:
        """Resolve column-name args for ``drop`` / ``drop_nulls(subset=...)``.

        Supports ``drop("a", "b")``, ``drop(["a", "b"])``, ``drop(cs.numeric())``
        when ``input_frame`` is supplied (selectors need a frame to resolve),
        and names bound to string(-list) constants.
        Returns column names in argument order (lists / selectors flattened in).
        """
        names: list[str] = []
        for arg in node.args:
            s = self._const_str(arg)
            if s is not None:
                names.append(s)
                continue
            lst = self._const_str_list(arg)
            if lst is not None:
                names.extend(lst)
                continue
            if input_frame is not None:
                sel = _resolve_selector(arg, input_frame)
                if sel is not None:
                    names.extend(sel)
        return names

    def _infer_drop_call(self, input_frame: FrameType, node: ast.Call) -> FrameType | None:
        targets = self._collect_drop_targets(node, input_frame)
        # ``strict=False`` is polars' documented "drop if present" idiom — a
        # missing target is a legal no-op rather than a ColumnNotFoundError
        # (issue #132; FP-direction twin of #125/#129). Default (strict=True)
        # keeps raising, so its static FAIL is preserved.
        strict = not _has_strict_false_kw(node)
        result_columns = dict(input_frame.columns)
        for name in targets:
            if name not in result_columns:
                if not strict:
                    # drop-if-present: the column is simply not removed.
                    continue
                if input_frame.rest is None:
                    self.errors.append(
                        tag(
                            COLUMN_NOT_FOUND,
                            f"drop: column '{name}' not found{input_frame.origin_note()}",
                        )
                    )
                elif name in input_frame.absent:
                    # Negative knowledge (issue #78): the column was
                    # already removed — polars drop (strict by default)
                    # raises ColumnNotFoundError on every execution.
                    self.errors.append(
                        tag(
                            COLUMN_NOT_FOUND,
                            f"drop: column '{name}' not found — it was removed "
                            f"earlier in this chain (drop/rename)",
                        )
                    )
                # Otherwise: the column may exist among the open frame's
                # unknown extras — dropping it is a no-op for the tracked
                # schema (but it is provably gone afterwards, see below).
                continue
            del result_columns[name]
        # Issue #78: every enumerable drop target is provably absent
        # afterwards — even targets that were never pinned (they may have
        # existed among the extras; either way the name is gone).
        absent = input_frame.absent | set(targets) if input_frame.rest is not None else None
        # @rowpoly preservation (pple-rowpoly-not-preserved): a predicate-keyed drop removes the
        # predicate's matches, so a caller extra (open ``rest`` OR a skolem
        # sentinel) that matches is dropped. ``drop("name")`` removes only
        # named columns (unknown extras survive) and never sets this. Sticky.
        this_reduces = _reduction_drops_unknown_extras(node, "drop")
        row_var_dropped = _row_var_may_be_dropped(input_frame) and (
            input_frame.row_var_dropped or this_reduces
        )
        return FrameType(
            columns=result_columns,
            strict=input_frame.strict,
            rest=input_frame.rest,
            absent=absent,
            nonstrict_schema=input_frame.nonstrict_schema,
            schema_name=input_frame.schema_name,
            row_var_dropped=row_var_dropped,
            row_var_drop_node=_row_var_drop_node(input_frame, node, "drop", this_reduces),
        )

    def _infer_rename_call(self, input_frame: FrameType, node: ast.Call) -> FrameType | None:
        if not node.args:
            return input_frame
        if not isinstance(node.args[0], ast.Dict):
            # A callable rename (``df.rename(lambda c: ...)``) cannot be
            # evaluated statically. Loud-degrade instead of silently pretending
            # identity (issue #131): the old names would otherwise produce
            # phantom missing/extra-column errors. Warn and untrack the schema.
            self.warnings.append(_unmodeled_method_warning(".rename()", frame=True))
            return None
        mapping_node = node.args[0]
        mapping: dict[str, str] = {}
        for key_node, val_node in zip(mapping_node.keys, mapping_node.values, strict=False):
            if key_node is None:
                continue
            old = _str_constant(key_node)
            new = _str_constant(val_node)
            if old is None or new is None:
                continue
            mapping[old] = new

        # Provable duplicate-output detection (reuses pple-duplicate-column). polars raises
        # DuplicateError at runtime when a rename yields two columns of the
        # same name. Two cases are provable from literal names:
        #   1. two sources mapped to the SAME target;
        #   2. a target that is a KNOWN present column NOT itself renamed
        #      away (a simultaneous swap renames the colliding name out at
        #      the same time, so it is not a collision).
        # A target that is not a known column (only maybe among an open
        # frame's extras) is NOT provable -> stay lenient.
        targets = list(mapping.values())
        flagged_dups: set[str] = set()
        for new in targets:
            if new in flagged_dups:
                continue
            # The existing column named ``new`` survives only if it is not
            # itself a rename source (``new not in mapping``); a swap renames
            # it away simultaneously, so there is no collision.
            collides_with_existing = new in input_frame.columns and new not in mapping
            duplicate_target = targets.count(new) > 1
            if collides_with_existing or duplicate_target:
                flagged_dups.add(new)
                self.errors.append(
                    tag(
                        DUPLICATE_COLUMN,
                        f"duplicate output column '{new}' in rename — "
                        f"polars rejects duplicate output names at runtime; "
                        f"rename one with a distinct name",
                    )
                )

        result_columns: dict[str, ColumnSpec] = {}
        for col_name, spec in input_frame.columns.items():
            new_name = mapping.get(col_name, col_name)
            result_columns[new_name] = spec
        for old, new in mapping.items():
            if old not in input_frame.columns:
                if input_frame.rest is not None:
                    if old in input_frame.absent:
                        # Negative knowledge (issue #78): renaming a
                        # provably removed column always raises.
                        self.errors.append(
                            tag(
                                COLUMN_NOT_FOUND,
                                f"rename: column '{old}' not found — it was "
                                f"removed earlier in this chain (drop/rename)",
                            )
                        )
                        continue
                    # The source may exist among the open frame's unknown
                    # extras — assume the rename succeeded (ADR-0006) and
                    # pin the target name.
                    result_columns.setdefault(new, ColumnSpec(dtype=Unknown()))
                    continue
                self.errors.append(
                    tag(
                        COLUMN_NOT_FOUND,
                        f"rename: column '{old}' not found{input_frame.origin_note()}",
                    )
                )
        # Issue #78: a renamed-away old name is provably absent afterwards
        # — unless some other entry renames INTO it (a swap). Rename
        # targets are provably present, clearing any stale marks.
        absent = None
        if input_frame.rest is not None:
            gone = set(mapping.keys()) - set(mapping.values())
            absent = (input_frame.absent | gone) - set(mapping.values())
        return FrameType(
            columns=result_columns,
            strict=input_frame.strict,
            rest=input_frame.rest,
            absent=absent,
            nonstrict_schema=input_frame.nonstrict_schema,
            schema_name=input_frame.schema_name,
        )

    def _infer_cast_call(self, input_frame: FrameType, node: ast.Call) -> FrameType | None:
        if not node.args:
            return input_frame
        first = node.args[0]
        if not isinstance(first, ast.Dict):
            # ``cast(pl.Int64)`` whole-frame form not handled — fall back to identity.
            return input_frame
        result_columns: dict[str, ColumnSpec] = dict(input_frame.columns)
        for key_node, val_node in zip(first.keys, first.values, strict=False):
            if key_node is None:
                continue
            col = _str_constant(key_node)
            if col is None:
                continue
            target = _resolve_pl_dtype(val_node)
            if target is None:
                continue
            spec = result_columns.get(col)
            if spec is None:
                if input_frame.rest is not None:
                    if col in input_frame.absent:
                        # Negative knowledge (issue #78): casting a
                        # provably removed column always raises.
                        self.errors.append(
                            tag(
                                COLUMN_NOT_FOUND,
                                f"cast: column '{col}' not found — it was removed "
                                f"earlier in this chain (drop/rename)",
                            )
                        )
                        continue
                    # The column may exist among the open frame's unknown
                    # extras — assume the cast succeeded (ADR-0006); its
                    # dtype is now exactly the target.
                    result_columns[col] = ColumnSpec(dtype=target)
                    continue
                self.errors.append(
                    tag(
                        COLUMN_NOT_FOUND,
                        f"cast: column '{col}' not found{input_frame.origin_note()}",
                    )
                )
                continue
            source_inner = spec.dtype.inner if isinstance(spec.dtype, Nullable) else spec.dtype
            if _cast_invalid(source_inner, target):
                # Issue #34: structurally impossible cast — flag and keep
                # the source spec rather than fabricating the target dtype.
                # ``strict=False`` exempts nothing (probed).
                self.errors.append(
                    tag(
                        INVALID_CAST,
                        f"cast: column '{col}' with dtype {source_inner} cannot be "
                        f"cast to {target} — polars raises InvalidOperationError "
                        f"even with strict=False",
                    )
                )
                continue
            result_dtype = _wrap_like(spec.dtype, target)
            if _has_strict_false_kw(node):
                nn = _cast_nonstrict_nullable(source_inner, target)
                if nn is not None:
                    result_dtype = nn
            result_columns[col] = ColumnSpec(
                dtype=result_dtype,
                required=spec.required,
            )
        return FrameType(
            columns=result_columns,
            strict=input_frame.strict,
            rest=input_frame.rest,
            absent=input_frame.absent,
            nonstrict_schema=input_frame.nonstrict_schema,
            schema_name=input_frame.schema_name,
        )

    def _infer_drop_nulls_call(self, input_frame: FrameType, node: ast.Call) -> FrameType | None:
        # subset can be passed positionally or as keyword
        subset: list[str] | None = None
        if node.args:
            single = self._const_str(node.args[0])
            cand = self._const_str_list(node.args[0]) or (None if single is None else [single])
            if cand is not None:
                subset = cand
        for kw in node.keywords:
            if kw.arg == "subset":
                single_kw = self._const_str(kw.value)
                cand2 = self._const_str_list(kw.value) or (
                    None if single_kw is None else [single_kw]
                )
                if cand2 is not None:
                    subset = cand2

        targets = subset if subset is not None else list(input_frame.columns.keys())
        result_columns: dict[str, ColumnSpec] = {}
        for col_name, spec in input_frame.columns.items():
            if col_name in targets:
                if col_name not in input_frame.columns and subset is not None:
                    self.errors.append(
                        tag(
                            COLUMN_NOT_FOUND,
                            f"drop_nulls: column '{col_name}' not found{input_frame.origin_note()}",
                        )
                    )
                inner = spec.dtype.inner if isinstance(spec.dtype, Nullable) else spec.dtype
                result_columns[col_name] = ColumnSpec(dtype=inner, required=spec.required)
            else:
                result_columns[col_name] = spec
        if subset is not None and input_frame.rest is None:
            # On an open frame a missing subset column may exist among the
            # unknown extras (ADR-0006) — not provably absent, stay silent.
            for s in subset:
                if s not in input_frame.columns:
                    self.errors.append(
                        tag(
                            COLUMN_NOT_FOUND,
                            f"drop_nulls: column '{s}' not found{input_frame.origin_note()}",
                        )
                    )
        return FrameType(
            columns=result_columns,
            strict=input_frame.strict,
            rest=input_frame.rest,
            absent=input_frame.absent,
            nonstrict_schema=input_frame.nonstrict_schema,
            schema_name=input_frame.schema_name,
        )

    def _collect_concat_frames(self, list_node: ast.expr) -> list[FrameType] | None:
        """Resolve a list/tuple-of-frames argument used by ``pl.concat([...])``."""
        if not isinstance(list_node, (ast.List, ast.Tuple)):
            return None
        out: list[FrameType] = []
        for elt in list_node.elts:
            ft = self._infer_expr_type(elt)
            if ft is None:
                return None
            out.append(ft)
        return out

    def _infer_concat_call(self, node: ast.Call) -> FrameType | None:
        if not node.args:
            return None
        frames = self._collect_concat_frames(node.args[0])
        if frames is None:
            return None
        how = "vertical"
        for kw in node.keywords:
            if kw.arg == "how" and isinstance(kw.value, ast.Constant):
                if isinstance(kw.value.value, str):
                    how = kw.value.value
        if (
            how == "horizontal"
            and polars_profile().removed_2_0_methods
            and any(
                kw.arg == "strict"
                and isinstance(kw.value, ast.Constant)
                and kw.value.value is False
                for kw in node.keywords
            )
        ):
            # Probed 2.1.0: ValueError — horizontal concat no longer pads.
            self._report_removed(
                node,
                "concat:strict",
                '`pl.concat(..., how="horizontal", strict=False)` was removed in '
                'polars 2.0; use `how="horizontal_extend"` to pad shorter frames',
            )
        try:
            if how == "vertical":
                return concat_vertical(frames)
            # ``horizontal_extend`` pads shorter frames with nulls (both
            # majors; plain ``horizontal`` stopped padding in 2.0). Padding
            # only happens on a height mismatch, which is data-dependent, so
            # it is modeled like ``horizontal`` — the same leniency 1.x's
            # padding ``horizontal`` always had.
            if how in ("horizontal", "horizontal_extend"):
                return concat_horizontal(frames)
            if how in ("diagonal", "diagonal_relaxed"):
                return concat_diagonal(frames)
        except ReshapeError as e:
            self.errors.append(tag(CONCAT_MISMATCH, str(e)))
            return None
        # Unsupported how — treat as vertical with a warning.
        try:
            return concat_vertical(frames)
        except ReshapeError as e:
            self.errors.append(tag(CONCAT_MISMATCH, str(e)))
            return None

    def _infer_frame_literal(self, node: ast.Call, lazy: bool) -> FrameType | None:
        """Infer the schema of ``pl.DataFrame({...})`` / ``pl.LazyFrame({...})``
        literal constructors (issue #25).

        Column names come from the data dict-literal keys; per-column dtypes
        from ``_frame_literal_value_dtype``. An explicit ``schema=`` wins
        entirely (it defines names + dtypes — even renaming data columns),
        whether the data argument is present, opaque, or missing; the
        list-of-names form gives those names ``Unknown`` dtypes.
        ``schema_overrides=`` patches individual data-inferred columns.

        Returns ``None`` when neither a readable data dict nor a readable
        ``schema=`` exists (``pl.DataFrame(some_var)`` is uninferable).
        The result is a closed, non-strict frame; ``is_lazy`` reflects the
        constructor used.
        """
        schema_kw: ast.expr | None = None
        overrides_kw: ast.expr | None = None
        for kw in node.keywords:
            if kw.arg == "schema":
                schema_kw = kw.value
            elif kw.arg == "schema_overrides":
                overrides_kw = kw.value

        columns: dict[str, DataType] = {}

        if schema_kw is not None:
            if isinstance(schema_kw, ast.Dict):
                for key_node, val_node in zip(schema_kw.keys, schema_kw.values, strict=False):
                    if key_node is None:
                        return None
                    name = _str_constant(key_node)
                    if name is None:
                        return None
                    columns[name] = _resolve_schema_dtype(val_node)
                return FrameType(columns=columns, is_lazy=lazy)
            names = _str_list_or_tuple(schema_kw)
            if names is not None:
                return FrameType(columns={n: Unknown() for n in names}, is_lazy=lazy)
            # Opaque ``schema=`` (a variable) — even the column names are
            # unknowable, so the whole literal is uninferable.
            return None

        if not node.args:
            # ``pl.DataFrame()`` is the provably EMPTY frame — closed
            # (ADR-0006 amendment: referencing any column is a proof).
            return FrameType({}, is_lazy=lazy)
        if not isinstance(node.args[0], ast.Dict):
            # ``pl.DataFrame(some_var)`` provably builds SOME frame — an
            # OPEN one (ADR-0006 amendment; untracked lost all downstream
            # checking).
            return FrameType({}, rest=RowVar("DataFrame"), is_lazy=lazy)
        data = node.args[0]
        for key_node, val_node in zip(data.keys, data.values, strict=False):
            if key_node is None:
                # ``{**spread}`` — names unknowable.
                return None
            name = _str_constant(key_node)
            if name is None:
                return None
            columns[name] = _frame_literal_value_dtype(val_node, self._lookup_const)

        if isinstance(overrides_kw, ast.Dict):
            for key_node, val_node in zip(overrides_kw.keys, overrides_kw.values, strict=False):
                if key_node is None:
                    continue
                name = _str_constant(key_node)
                if name is None or name not in columns:
                    continue
                columns[name] = _resolve_schema_dtype(val_node)

        return FrameType(columns=columns, is_lazy=lazy)

    def _infer_vstack_call(self, input_frame: FrameType, node: ast.Call) -> FrameType | None:
        if not node.args:
            return input_frame
        other = self._infer_expr_type(node.args[0])
        if other is None:
            return input_frame
        try:
            return concat_vertical([input_frame, other])
        except ReshapeError as e:
            self.errors.append(tag(CONCAT_MISMATCH, str(e)))
            return None

    def _infer_hstack_call(self, input_frame: FrameType, node: ast.Call) -> FrameType | None:
        if not node.args:
            return input_frame
        arg = node.args[0]
        # List-of-Series form: ``df.hstack([pl.Series("q3", ..., dtype=Int64)])``
        # (issue #134). A Series literal with a constant name and explicit
        # ``dtype=`` contributes that column; if any element can't be resolved
        # statically, loud-degrade (warn + untrack) rather than silently add
        # nothing.
        if isinstance(arg, (ast.List, ast.Tuple)):
            specs: dict[str, ColumnSpec] = {}
            for el in arg.elts:
                resolved = self._series_literal_spec(el)
                if resolved is None:
                    self.warnings.append(_unmodeled_method_warning(".hstack()", frame=True))
                    return None
                name, dtype = resolved
                specs[name] = ColumnSpec(dtype=dtype)
            try:
                return concat_horizontal([input_frame, FrameType(columns=specs)])
            except ReshapeError as e:
                self.errors.append(tag(CONCAT_MISMATCH, str(e)))
                return None
        other = self._infer_expr_type(arg)
        if other is None:
            return input_frame
        try:
            return concat_horizontal([input_frame, other])
        except ReshapeError as e:
            self.errors.append(tag(CONCAT_MISMATCH, str(e)))
            return None

    @staticmethod
    def _series_literal_spec(node: ast.expr) -> tuple[str, DataType] | None:
        """Resolve a ``pl.Series(name, ..., dtype=T)`` literal to ``(name, dtype)``.

        Returns ``None`` when the node is not a ``pl.Series(...)`` call, or when
        the name / dtype can't be read from literals (issue #134) — the caller
        then loud-degrades instead of guessing.
        """
        if not isinstance(node, ast.Call):
            return None
        func = node.func
        if not (
            isinstance(func, ast.Attribute)
            and func.attr == "Series"
            and isinstance(func.value, ast.Name)
            and func.value.id == "pl"
        ):
            return None
        name: str | None = _str_constant(node.args[0]) if node.args else None
        dtype: DataType | None = None
        for kw in node.keywords:
            if kw.arg == "name":
                name = _str_constant(kw.value)
            elif kw.arg == "dtype":
                dtype = _resolve_pl_dtype(kw.value)
        if name is None or dtype is None:
            return None
        return name, dtype

    def _infer_explode_call(self, input_frame: FrameType, node: ast.Call) -> FrameType | None:
        targets: list[str] = []
        for arg in node.args:
            s = self._const_str(arg)
            if s is not None:
                targets.append(s)
                continue
            lst = self._const_str_list(arg)
            if lst is not None:
                targets.extend(lst)
        if not targets:
            return input_frame

        # ``explode(empty_as_null=True)`` (polars 1.42) turns an empty sub-list
        # into a NULL element, so exploding ``List[T]`` yields a nullable ``T`` —
        # the same null-injection tracked for ``shift``/``diff`` (#123). Read only
        # an explicit literal; the bare default stays non-null (see #123).
        empty_as_null = any(
            kw.arg == "empty_as_null"
            and isinstance(kw.value, ast.Constant)
            and kw.value.value is True
            for kw in node.keywords
        )

        result_columns: dict[str, ColumnSpec] = dict(input_frame.columns)
        for col in targets:
            spec = result_columns.get(col)
            if spec is None:
                # On an open frame the column may exist among the unknown
                # extras — treat it as present, exploding to Unknown.
                if input_frame.rest is not None:
                    result_columns[col] = ColumnSpec(dtype=Unknown())
                    continue
                self.errors.append(tag(EXPLODE, f"explode: column '{col}' not found"))
                continue
            inner = spec.dtype
            outer_nullable = isinstance(inner, Nullable)
            if outer_nullable:
                inner = inner.inner  # type: ignore[union-attr]
            if isinstance(inner, Unknown):
                # An Unknown column might hold lists — exploding it yields
                # elements of an unknown dtype, never an error.
                unknown_elem: DataType = Unknown()
                if outer_nullable or empty_as_null:
                    unknown_elem = Nullable(unknown_elem)
                result_columns[col] = ColumnSpec(dtype=unknown_elem, required=spec.required)
                continue
            # Both containers explode to their element dtype (probed:
            # Array(Int64, 3) explodes to Int64; issue #53).
            if not isinstance(inner, (ListT, Array)):
                self.errors.append(
                    tag(EXPLODE, f"explode: column '{col}' is {spec.dtype}, not List/Array")
                )
                continue
            elem_dtype: DataType = inner.inner
            if outer_nullable or empty_as_null:
                elem_dtype = Nullable(elem_dtype)
            result_columns[col] = ColumnSpec(dtype=elem_dtype, required=spec.required)
        return FrameType(
            columns=result_columns,
            strict=input_frame.strict,
            rest=input_frame.rest,
            absent=input_frame.absent,
            nonstrict_schema=input_frame.nonstrict_schema,
            schema_name=input_frame.schema_name,
        )

    def _infer_unpivot_call(self, input_frame: FrameType, node: ast.Call) -> FrameType | None:
        index: list[str] = []
        on: list[str] = []
        variable_name = "variable"
        value_name = "value"
        for kw in node.keywords:
            if kw.arg == "index":
                lst = self._const_str_list(kw.value)
                single = self._const_str(kw.value)
                if lst is not None:
                    index = lst
                elif single is not None:
                    index = [single]
            elif kw.arg == "on":
                lst = self._const_str_list(kw.value)
                single = self._const_str(kw.value)
                if lst is not None:
                    on = lst
                elif single is not None:
                    on = [single]
            elif kw.arg == "variable_name":
                cand = self._const_str(kw.value)
                if cand is not None:
                    variable_name = cand
            elif kw.arg == "value_name":
                cand = self._const_str(kw.value)
                if cand is not None:
                    value_name = cand
        try:
            return infer_unpivot(
                input_frame,
                index=index,
                on=on,
                variable_name=variable_name,
                value_name=value_name,
            )
        except ReshapeError as e:
            self.errors.append(tag(UNPIVOT, str(e)))
            return None

    def _infer_pivot_call(self, input_frame: FrameType, node: ast.Call) -> FrameType | None:
        """``df.pivot(on=..., index=..., values=...)``.

        The output schema depends on the *runtime values* of the ``on``
        column, which polypolarism cannot see. Instead of guessing, we emit
        ``pplw-data-dependent-schema`` with a copy-pasteable annotation suggestion built from
        the call site. Users who assign the result to a
        ``DataFrame[Schema]``-annotated variable get the schema applied
        through the existing ``AnnAssign`` path.
        """
        index_cols: list[str] = []
        on_col: str | None = None
        values_col: str | None = None
        for kw in node.keywords:
            if kw.arg == "index":
                lst = _str_list_or_tuple(kw.value)
                single = _str_constant(kw.value)
                if lst is not None:
                    index_cols = lst
                elif single is not None:
                    index_cols = [single]
            elif kw.arg == "on":
                cand = _str_constant(kw.value)
                if cand is not None:
                    on_col = cand
            elif kw.arg == "values":
                cand = _str_constant(kw.value)
                if cand is not None:
                    values_col = cand

        # Build a minimally helpful annotation hint when the call shape is
        # readable. Otherwise just emit the generic warning.
        hint = ""
        if index_cols and values_col is not None:
            value_dtype = input_frame.get_column_type(values_col)
            value_str = str(value_dtype) if value_dtype is not None else "T"
            index_lines = []
            for c in index_cols:
                idx_dtype = input_frame.get_column_type(c)
                idx_str = str(idx_dtype) if idx_dtype is not None else "T"
                index_lines.append(f"{c}: pl.{idx_str}")
            on_label = f"each value of '{on_col}'" if on_col else "each pivoted column"
            hint = (
                " Suggested annotation:\n"
                "      class PivotedOut(pa.DataFrameModel):\n"
                + "".join(f"          {line}\n" for line in index_lines)
                + f"          # one column per {on_label}, dtype pl.{value_str}\n"
                "      result: DataFrame[PivotedOut] = df.pivot(...)"
            )

        self.warnings.append(
            tag(
                DATA_DEPENDENT_SCHEMA,
                "pivot: output schema depends on the runtime values of the "
                "`on` column, so polypolarism cannot infer it. Assign the "
                "result to a `DataFrame[Schema]`-annotated variable to give "
                "the analyser a schema to check against." + hint,
            )
        )
        return None

    def _infer_to_dummies_call(self, input_frame: FrameType, node: ast.Call) -> FrameType | None:
        """``df.to_dummies(columns)`` — value-dependent, like pivot (issue #74).

        The output columns are one UInt8 indicator per *runtime value* of
        each dummied column (``c`` -> ``c_a``, ``c_b``, ...; probed on
        polars 1.41.2, identical on 1.37.0), which polypolarism cannot
        see. Same treatment as ``pivot``: emit ``pplw-data-dependent-schema`` with an
        annotation suggestion instead of silently failing inference.
        """
        # ``columns`` is the only positional parameter (probed signature:
        # ``to_dummies(columns=None, *, separator, drop_first, drop_nulls)``).
        cols_node: ast.expr | None = node.args[0] if node.args else None
        for kw in node.keywords:
            if kw.arg == "columns":
                cols_node = kw.value
        dummied: list[str] | None = None
        if cols_node is None:
            # No selection: every column is dummied (only enumerable on a
            # closed frame).
            if input_frame.rest is None:
                dummied = list(input_frame.columns)
        else:
            single = _str_constant(cols_node)
            multi = _str_list_or_tuple(cols_node)
            if single is not None:
                dummied = [single]
            elif multi is not None:
                dummied = multi

        # Build a copy-pasteable hint when the call shape is readable and
        # the receiver is closed: passthrough columns keep their dtype,
        # dummied columns expand to one UInt8 indicator per value.
        hint = ""
        if dummied is not None and input_frame.rest is None:
            passthrough_lines = [
                f"{name}: pl.{spec.dtype}"
                for name, spec in input_frame.columns.items()
                if name not in dummied
            ]
            dummied_lines = [
                f"# one pl.UInt8 column per value of '{c}' (named '{c}_<value>')" for c in dummied
            ]
            hint = (
                " Suggested annotation:\n"
                "      class DummiesOut(pa.DataFrameModel):\n"
                + "".join(f"          {line}\n" for line in passthrough_lines)
                + "".join(f"          {line}\n" for line in dummied_lines)
                + "      result: DataFrame[DummiesOut] = df.to_dummies(...)"
            )

        self.warnings.append(
            tag(
                DATA_DEPENDENT_SCHEMA,
                "to_dummies: output column names depend on the runtime "
                "values of the dummied columns, so polypolarism cannot "
                "infer the schema. Assign the result to a "
                "`DataFrame[Schema]`-annotated variable to give the "
                "analyser a schema to check against." + hint,
            )
        )
        return None

    def _infer_null_count_call(self, input_frame: FrameType) -> FrameType:
        """``df.null_count()`` — same column names, every dtype UInt32 (issue #74).

        Probed (polars 1.41.2, identical on 1.37.0): one row holding the
        per-column null tally; every column — Nullable or not — maps to a
        non-null UInt32 of the same name, on both DataFrame and LazyFrame.
        Optional columns stay optional (absent input column, absent tally);
        an open receiver stays open (unknown extras are tallied too).
        """
        columns = {
            name: ColumnSpec(dtype=UInt32(), required=spec.required)
            for name, spec in input_frame.columns.items()
        }
        return FrameType(
            columns, rest=input_frame.rest, is_lazy=input_frame.is_lazy, absent=input_frame.absent
        )

    def _infer_upsample_call(self, input_frame: FrameType, node: ast.Call) -> FrameType:
        """``df.upsample(time_column, every=..., group_by=...)`` (issue #74).

        Identity schema, but the inserted gap rows are null-filled in every
        column except the keys — so non-key columns become Nullable.
        Probed (polars 1.41.2, identical on 1.37.0): the time column keeps
        its dtype (Datetime unit included) and stays non-null; ``group_by``
        columns are filled per group and stay non-null; everything else
        gains nulls. Eager-only — ``pl.LazyFrame`` has no ``upsample``
        (pple-eager-only-method is raised by the eager/lazy gate before this runs).
        """
        # Keys: ``time_column`` (the only positional parameter; probed
        # signature ``upsample(time_column, *, every, group_by=None,
        # maintain_order=False)``) plus the ``group_by`` column(s).
        keys: set[str] = set()
        if node.args:
            cand = _str_constant(node.args[0])
            if cand is not None:
                keys.add(cand)
        for kw in node.keywords:
            if kw.arg == "time_column":
                cand = _str_constant(kw.value)
                if cand is not None:
                    keys.add(cand)
            elif kw.arg == "group_by":
                single = _str_constant(kw.value)
                multi = _str_list_or_tuple(kw.value)
                if single is not None:
                    keys.add(single)
                elif multi is not None:
                    keys.update(multi)
        columns: dict[str, ColumnSpec] = {}
        for name, spec in input_frame.columns.items():
            if name in keys or isinstance(spec.dtype, Nullable):
                columns[name] = spec
            else:
                columns[name] = ColumnSpec(dtype=Nullable(spec.dtype), required=spec.required)
        return FrameType(
            columns, rest=input_frame.rest, is_lazy=input_frame.is_lazy, absent=input_frame.absent
        )

    def _infer_join_where_call(self, input_frame: FrameType, node: ast.Call) -> FrameType:
        """``df.join_where(other, *predicates)`` — degrade, don't guess (issue #74).

        polars documents the method as experimental ("It may be changed at
        any point without it being considered a breaking change"), so
        encoding its schema would couple polypolarism to an API polars
        reserves the right to change silently. Instead of the old hard
        "Could not infer return type" we return an OPEN frame (correct
        code passes via the open-frame leniency, visibly) and surface a
        pplw-unmodeled-method so the degradation is reviewable. The observed schema —
        left + right columns with ``_right`` suffix on collisions, probed
        identical on polars 1.37.0–1.41.2 — is a candidate for precise
        inference if/when polars stabilizes the API.
        """
        # Walk the ``other`` frame argument so diagnostics nested in it
        # (e.g. ``a.join_where(b.select(...), ...)``) still surface.
        if node.args:
            self._infer_expr_type(node.args[0])
        # Deduped per source call: ``.agg()`` chains analyze the grouped
        # receiver twice (laziness probe + _infer_agg_call).
        key = (node.lineno, node.col_offset, "join_where")
        if key not in self._warned_frame_calls:
            self._warned_frame_calls.add(key)
            self.warnings.append(
                tag(
                    UNMODELED_METHOD,
                    "`.join_where()` is experimental in polars (its schema "
                    "may change without notice), so polypolarism does not "
                    "track its result schema — downstream checks weaken. "
                    "Validate the result against a schema "
                    "(`Schema.validate(...)`) to keep checking precise.",
                )
            )
        return FrameType({}, rest=RowVar("join_where"), is_lazy=input_frame.is_lazy)

    def _infer_unnest_call(self, input_frame: FrameType, node: ast.Call) -> FrameType | None:
        """``df.unnest("s")`` / ``unnest(["a","b"])`` flattens Struct columns."""
        targets: list[str] = []
        for arg in node.args:
            single = _str_constant(arg)
            multi = _str_list_or_tuple(arg)
            if single is not None:
                targets.append(single)
            elif multi is not None:
                targets.extend(multi)
        if not targets:
            return input_frame

        result_columns: dict[str, ColumnSpec] = dict(input_frame.columns)
        result_rest = input_frame.rest
        for col in targets:
            spec = result_columns.get(col)
            if spec is None:
                # On an open frame the column may exist among the unknown
                # extras — its fields stay unknown, the frame stays open.
                if input_frame.rest is None:
                    self.errors.append(tag(EXPLODE, f"unnest: column '{col}' not found"))
                continue
            inner = spec.dtype
            outer_nullable = isinstance(inner, Nullable)
            if outer_nullable:
                inner = inner.inner  # type: ignore[union-attr]
            if isinstance(inner, Unknown):
                # Unnesting a struct whose fields we can't see: the column
                # disappears and an unknown set of field columns appears —
                # the result is an open frame.
                del result_columns[col]
                result_rest = RowVar("unnest")
                continue
            if not isinstance(inner, Struct):
                self.errors.append(
                    tag(EXPLODE, f"unnest: column '{col}' is {spec.dtype}, not Struct{{...}}")
                )
                continue
            del result_columns[col]
            if inner.open:
                # OPEN struct (backlog C-9): fields beyond the pinned ones
                # are unknown — the result frame opens, like the Unknown
                # branch above, but the pinned fields still register.
                result_rest = RowVar("unnest")
            for field_name, field_dtype in inner.fields.items():
                if field_name in result_columns:
                    # polars raises DuplicateError unconditionally when an
                    # unnested field collides with a pre-existing column or a
                    # previously-unnested field (issue #145). Fields of the same
                    # struct can't collide; a collision against an open frame's
                    # unknown extras is not provable and stays silent.
                    self.errors.append(
                        tag(
                            DUPLICATE_COLUMN,
                            f"unnest: field '{field_name}' collides with an existing "
                            f"column — polars raises DuplicateError at runtime; "
                            f"rename the field or column first",
                        )
                    )
                    continue
                wrapped: DataType = field_dtype
                if outer_nullable and not isinstance(wrapped, Nullable):
                    wrapped = Nullable(wrapped)
                result_columns[field_name] = ColumnSpec(dtype=wrapped, required=spec.required)
        return FrameType(columns=result_columns, strict=input_frame.strict, rest=result_rest)

    def _infer_filter_call(self, input_frame: FrameType, node: ast.Call) -> FrameType | None:
        """Identity-typed, but validate every predicate (issue #28).

        Each positional predicate is walked through the expression analyzer
        (so missing-column refs keep surfacing pple-column-not-found) and its resolved
        dtype is checked: a known non-Boolean predicate is pple-non-boolean-predicate. A bare
        string constant (or a constant-bound name) is a column reference,
        not a Utf8 literal. Unresolved / Unknown dtypes are never flagged.
        Kwarg constraints (``filter(a=1)``) are equality comparisons —
        boolean by construction, so only their value expressions are walked.
        """
        expr_analyzer = ExpressionAnalyzer(
            input_frame,
            warnings=self.warnings,
            registry=self.registry,
            int_consts=self._int_consts(),
            schema_registry=self.schema_registry,
            param_relax_info=self.param_relax_info,
        )
        for arg in node.args:
            dtype: DataType | None
            col_ref = self._const_str(arg)
            if col_ref is not None:
                # ``filter("flag")`` ≡ ``filter(pl.col("flag"))``: resolve
                # against the frame — pple-column-not-found on closed frames, Unknown on
                # open ones (the column may be among the unseen extras).
                try:
                    dtype = infer_col(col_ref, input_frame)
                except ColumnNotFoundError as e:
                    # Hardcoded pple-column-not-found here (closed-frame filter path);
                    # carry the column structurally without touching the text.
                    expr_analyzer.errors.append(
                        tagged_error(COLUMN_NOT_FOUND, str(e), column=getattr(e, "column", None))
                    )
                    continue
            else:
                _, dtype = expr_analyzer.analyze_select_expr(arg)
            pred_error = _nonboolean_predicate_error(dtype)
            if pred_error is not None:
                expr_analyzer.errors.append(pred_error)
        for kw in node.keywords:
            expr_analyzer.analyze_select_expr(kw.value)
        self.errors.extend(expr_analyzer.errors)
        return input_frame

    def _infer_sort_call(self, input_frame: FrameType, node: ast.Call) -> FrameType | None:
        """Identity-typed, but validate that every sort key exists (issue #29).

        Keys come from positional args and the ``by=`` kwarg: string
        constants, list/tuple-of-string literals, constant-bound names,
        selectors (which resolve against the frame, so they can't name a
        missing column) and ``pl.col(...)`` expressions (walked through the
        expression analyzer so pple-column-not-found fires). A string key missing from a
        closed frame is pple-column-not-found; open frames stay error-free. The modifier
        kwargs (``descending=`` / ``nulls_last=`` / ``maintain_order=`` /
        ``multithreaded=``) are ignored.
        """
        key_nodes: list[ast.expr] = list(node.args)
        for kw in node.keywords:
            if kw.arg == "by":
                key_nodes.append(kw.value)

        expr_analyzer = ExpressionAnalyzer(
            input_frame,
            warnings=self.warnings,
            registry=self.registry,
            int_consts=self._int_consts(),
            schema_registry=self.schema_registry,
            param_relax_info=self.param_relax_info,
        )
        for key_node in key_nodes:
            if _resolve_selector(key_node, input_frame) is not None:
                continue
            single = self._const_str(key_node)
            names = [single] if single is not None else self._const_str_list(key_node)
            if names is None:
                # Expression key (``pl.col(...)`` chains etc.) — walk it for
                # its pple-column-not-found side effects; anything unrecognised stays silent.
                expr_analyzer.analyze_select_expr(key_node)
                continue
            for name in names:
                if name not in input_frame.columns and input_frame.rest is None:
                    self.errors.append(
                        tag(
                            COLUMN_NOT_FOUND,
                            f"sort: column '{name}' not found{input_frame.origin_note()}",
                        )
                    )
        self.errors.extend(expr_analyzer.errors)
        return input_frame

    def _infer_unique_call(self, input_frame: FrameType, node: ast.Call) -> FrameType | None:
        """Identity-typed, but validate the ``subset=`` columns (issue #35).

        ``unique(subset=None, *, keep, maintain_order)`` — the subset can be
        passed positionally or as the ``subset=`` kwarg: a string constant, a
        list/tuple of strings, a constant-bound name, or a selector (which
        resolves against the frame, so it can't name a missing column). A
        subset column missing from a closed frame is pple-column-not-found — polars raises
        ColumnNotFoundError at runtime; open frames stay lenient. The
        ``keep=`` / ``maintain_order=`` modifiers are ignored.
        """
        subset_nodes: list[ast.expr] = list(node.args[:1])
        for kw in node.keywords:
            if kw.arg == "subset":
                subset_nodes.append(kw.value)

        for subset_node in subset_nodes:
            if _resolve_selector(subset_node, input_frame) is not None:
                continue
            single = self._const_str(subset_node)
            names = [single] if single is not None else self._const_str_list(subset_node)
            if names is None:
                # Expression subset (``pl.col(...)`` etc.) or an unresolvable
                # variable — stay silent rather than guess.
                continue
            for name in names:
                if name not in input_frame.columns and input_frame.rest is None:
                    self.errors.append(
                        tag(COLUMN_NOT_FOUND, f"unique: subset column '{name}' not found")
                    )
        return input_frame

    def _infer_with_row_index_call(
        self, input_frame: FrameType, node: ast.Call
    ) -> FrameType | None:
        name = "index"
        if node.args:
            cand = _str_constant(node.args[0])
            if cand is not None:
                name = cand
        for kw in node.keywords:
            if kw.arg == "name":
                cand2 = _str_constant(kw.value)
                if cand2 is not None:
                    name = cand2

        result_columns: dict[str, ColumnSpec] = {name: ColumnSpec(dtype=UInt32())}
        for col_name, spec in input_frame.columns.items():
            if col_name == name:
                self.errors.append(
                    tag(COLUMN_NAME_COLLISION, f"with_row_index: column '{name}' already exists")
                )
                continue
            result_columns[col_name] = spec
        return FrameType(
            columns=result_columns,
            strict=input_frame.strict,
            rest=input_frame.rest,
            absent=input_frame.absent,
            nonstrict_schema=input_frame.nonstrict_schema,
            schema_name=input_frame.schema_name,
        )


def _strip_optional_frame(node: ast.expr) -> ast.expr:
    """Unwrap ``Optional[T]`` / ``T | None`` to ``T`` (issue #106).

    A frame attribute declared Optional still stashes a real frame on the
    present (``is not None``) path, so we resolve it to its non-None frame
    type. Non-Optional annotations pass through unchanged.
    """
    if isinstance(node, ast.Subscript) and (
        (isinstance(node.value, ast.Name) and node.value.id == "Optional")
        or (isinstance(node.value, ast.Attribute) and node.value.attr == "Optional")
    ):
        return node.slice
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.BitOr):
        if isinstance(node.right, ast.Constant) and node.right.value is None:
            return node.left
        if isinstance(node.left, ast.Constant) and node.left.value is None:
            return node.right
    return node


def _resolve_attr_frame(
    annotation: ast.expr,
    schema_registry: SchemaRegistry,
    name: str,
) -> FrameType | None:
    """Resolve a frame attribute's annotation to a FrameType (issues #104/#106/#108).

    Mirrors the signature param rule: ``DataFrame[Schema]`` /
    ``LazyFrame[Schema]`` resolve to the schema's frame; a bare
    ``pl.DataFrame`` / ``pl.LazyFrame`` to an empty open frame; ``Optional``
    is unwrapped first. Returns ``None`` for non-frame annotations.
    """
    annotation = _strip_optional_frame(annotation)
    frame_type, _ = _resolve_declared_type(annotation, schema_registry)
    if frame_type is None:
        bare_head = bare_frame_annotation(annotation)
        if bare_head is not None:
            frame_type = FrameType({}, rest=RowVar(name), is_lazy=bare_head == "LazyFrame")
    return frame_type


def _is_property_method(node: ast.stmt) -> bool:
    """True for a ``@property``-decorated method (issue #108)."""
    if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
        return False
    return any(isinstance(d, ast.Name) and d.id == "property" for d in node.decorator_list)


def _find_rowpoly_decorator(node: ast.FunctionDef | ast.AsyncFunctionDef) -> ast.Call | None:
    """The first ``@rowpoly(...)`` decorator Call node, else ``None`` (C-14).

    Matches both the bare (``@rowpoly(...)``) and attribute
    (``@pp.rowpoly(...)`` / ``@polypolarism.rowpoly(...)``) spellings. A bare
    ``@rowpoly`` with no call is not matched — the row variable needs an
    argument.
    """
    for deco in node.decorator_list:
        if not isinstance(deco, ast.Call):
            continue
        func = deco.func
        if isinstance(func, ast.Name):
            deco_name = func.id
        elif isinstance(func, ast.Attribute):
            deco_name = func.attr
        else:
            continue
        if deco_name == "rowpoly":
            return deco
    return None


def _rowpoly_row_var(node: ast.FunctionDef | ast.AsyncFunctionDef) -> str | None:
    """Shared row-variable name from a positional ``@rowpoly("R")``, else None.

    Only the positional string-literal form binds a single shared row variable
    (the Tier 2-4 surface). The per-parameter keyword form
    (``@rowpoly(a="R1", b="R2")``, Tier 5) is read by
    ``_rowpoly_param_row_vars`` instead and leaves this ``None``. A non-literal
    argument is ignored — the row variable needs a statically-known name.
    The decorator stays a runtime no-op (see ``polypolarism.rowpoly``).
    """
    deco = _find_rowpoly_decorator(node)
    if deco is None or not deco.args:
        return None
    arg = deco.args[0]
    if isinstance(arg, ast.Constant) and isinstance(arg.value, str):
        return arg.value
    return None


def _rowpoly_param_row_vars(node: ast.FunctionDef | ast.AsyncFunctionDef) -> dict[str, str]:
    """Per-parameter row variables from ``@rowpoly(a="R1", b="R2")`` (C-14 Tier 5).

    Maps each named parameter to its row-variable name (string-literal values
    only; non-literal values are skipped). Names a distinct row variable per
    frame parameter so a join / concat helper can preserve every side's extra
    columns. Empty when only the positional form (or no decorator) is present.
    """
    deco = _find_rowpoly_decorator(node)
    if deco is None:
        return {}
    out: dict[str, str] = {}
    for kw in deco.keywords:
        if kw.arg is None:  # ``**kwargs`` spread — not a parameter name
            continue
        if kw.arg == "drops":  # the declared row-variable restriction, not a param
            continue
        if isinstance(kw.value, ast.Constant) and isinstance(kw.value.value, str):
            out[kw.arg] = kw.value.value
    return out


def _rowpoly_drops(node: ast.FunctionDef | ast.AsyncFunctionDef) -> ast.expr | None:
    """The declared ``drops=`` selector of a positional ``@rowpoly("R", drops=...)``.

    ``drops=`` lets a helper DECLARE that it intentionally removes a
    pattern-class of the caller's extras (a sanitizer stripping every
    ``_internal_*`` column) while preserving everything else. The declared
    selector relaxes the pple-rowpoly-not-preserved preservation check for exactly that pattern and
    is excluded from the threaded caller extras at the call site.

    Returns the selector/regex AST node when ``drops=`` is a RECOGNISED
    selector form (``cs.starts_with(...)``, ``cs.matches(...)``,
    ``cs.numeric()``, ``pl.exclude("^re$")``, ``pl.col("^re$")``, selector
    algebra over those, ...). A non-selector / unresolvable value is ignored
    (lenient — treated as if ``drops=`` were absent) so a typo cannot silently
    widen the relaxation. Only the positional ``@rowpoly("R", drops=...)`` form
    is read here; combining ``drops=`` with the per-parameter keyword surface
    (``@rowpoly(a="R1", b="R2", drops=...)``) is deferred — the per-param form
    leaves this ``None``.

    The decorator stays a runtime no-op: ``drops=cs.starts_with("_")`` passes a
    real selector object to ``polypolarism.rowpoly``, whose ``*args, **kwargs``
    signature accepts and discards it (see ``polypolarism.rowpoly``).
    """
    deco = _find_rowpoly_decorator(node)
    if deco is None:
        return None
    # Defer the per-parameter keyword form: a ``drops=`` alongside
    # ``@rowpoly(a="R1", b="R2")`` is ambiguous (which row variable does it
    # restrict?) and out of scope for now — leave it None.
    if any(kw.arg is not None and kw.arg != "drops" for kw in deco.keywords):
        return None
    for kw in deco.keywords:
        if kw.arg != "drops":
            continue
        # Only a recognised selector/regex shape arms the relaxation; anything
        # else is ignored (lenient — behave as if ``drops=`` were absent).
        if _classify_selector(kw.value) is not None:
            return kw.value
        return None
    return None


def _collect_class_attr_frames(
    class_node: ast.ClassDef,
    schema_registry: SchemaRegistry,
) -> dict[str, FrameType]:
    """Map ``self.<attr>`` to a FrameType from a class body (issues #104/#105/#108).

    Resolves frame-typed attributes declared as:

    - ``__init__``'s ``self.<attr> = <frame-param>`` assignment (#104);
    - a class-level / ``@dataclass`` field annotation
      ``<attr>: DataFrame[Schema]`` (#108);
    - a ``@property`` whose return annotation is a frame (#108).

    All forms read the frame type from a ``DataFrame[Schema]`` /
    ``LazyFrame[Schema]`` (or bare ``pl.DataFrame`` / ``pl.LazyFrame``,
    Optional unwrapped) annotation. Other RHS forms (computed frames,
    non-frame attrs, attributes set only via a helper method) are skipped —
    the checkable case is "the attribute *declares* a frame type". Conflicts
    resolve in declaration → property → ``__init__`` order (the constructor
    assignment, the most concrete, wins).
    """
    attrs: dict[str, FrameType] = {}

    # Class-level / @dataclass field annotations: ``src: DataFrame[KV]``.
    for stmt in class_node.body:
        if isinstance(stmt, ast.AnnAssign) and isinstance(stmt.target, ast.Name):
            frame_type = _resolve_attr_frame(stmt.annotation, schema_registry, stmt.target.id)
            if frame_type is not None:
                attrs[stmt.target.id] = frame_type

    # @property methods whose return annotation is a frame.
    for stmt in class_node.body:
        if _is_property_method(stmt):
            assert isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef))
            if stmt.returns is not None:
                frame_type = _resolve_attr_frame(stmt.returns, schema_registry, stmt.name)
                if frame_type is not None:
                    attrs[stmt.name] = frame_type

    # __init__'s ``self.<attr> = <frame-param>`` (most concrete — wins).
    init_node: ast.FunctionDef | ast.AsyncFunctionDef | None = None
    for stmt in class_node.body:
        if isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef)) and stmt.name == "__init__":
            init_node = stmt
            break
    if init_node is not None:
        param_frames: dict[str, FrameType] = {}
        for arg in init_node.args.args:
            if arg.annotation:
                frame_type = _resolve_attr_frame(arg.annotation, schema_registry, arg.arg)
                if frame_type is not None:
                    param_frames[arg.arg] = frame_type
        for stmt in init_node.body:
            if not isinstance(stmt, ast.Assign) or len(stmt.targets) != 1:
                continue
            target = stmt.targets[0]
            if (
                isinstance(target, ast.Attribute)
                and isinstance(target.value, ast.Name)
                and target.value.id == "self"
                and isinstance(stmt.value, ast.Name)
                and stmt.value.id in param_frames
            ):
                attrs[target.attr] = param_frames[stmt.value.id]

    return attrs


def _extract_function_signature(
    func_node: ast.FunctionDef | ast.AsyncFunctionDef,
    schema_registry: SchemaRegistry,
) -> FunctionSignature | None:
    """Extract type signature from a function definition."""
    parameters: dict[str, tuple[int, FrameType]] = {}
    return_type: FrameType | None = None

    # Extract parameter types
    for idx, arg in enumerate(func_node.args.args):
        if arg.annotation:
            frame_type, _ = _resolve_declared_type(arg.annotation, schema_registry)
            if frame_type is None:
                # Bare ``pl.DataFrame`` / ``pl.LazyFrame`` params (ADR-0006)
                # register as empty open frames so call sites type-check
                # (any frame satisfies them) and laziness is enforced.
                bare_head = bare_frame_annotation(arg.annotation)
                if bare_head is not None:
                    frame_type = FrameType(
                        {}, rest=RowVar(arg.arg), is_lazy=bare_head == "LazyFrame"
                    )
            if frame_type is not None:
                parameters[arg.arg] = (idx, frame_type)

    # Extract return type
    if func_node.returns:
        frame_type, _ = _resolve_declared_type(func_node.returns, schema_registry)
        if frame_type is None:
            # Bare ``-> pl.DataFrame`` / ``-> pl.LazyFrame`` (ADR-0006, issue
            # #103): the callee declares no schema, but its result provably
            # IS a frame. Bind it OPEN at call sites — assumption semantics,
            # consistent with bare parameters and non-strict returns (issue
            # #81) — instead of dropping all downstream checking ("could not
            # infer return type"). The callee's own body is unaffected; this
            # only shapes what a CALLER sees from ``helper(...)``.
            bare_head = bare_frame_annotation(func_node.returns)
            if bare_head is not None:
                frame_type = FrameType(
                    {}, rest=RowVar(func_node.name), is_lazy=bare_head == "LazyFrame"
                )
        if frame_type is not None:
            return_type = frame_type

    # Return None if no DataFrame annotations found
    if not parameters and return_type is None:
        return None

    return FunctionSignature(
        name=func_node.name,
        parameters=parameters,
        return_type=return_type,
        lineno=func_node.lineno,
        row_var=_rowpoly_row_var(func_node),
        param_row_vars=_rowpoly_param_row_vars(func_node),
        rowpoly_drops=_rowpoly_drops(func_node),
    )


# Sentinel column-name prefix for skolemized row variables. The NUL byte
# cannot appear in real source, so a column whose name starts with this is
# always a probe sentinel (never a caller column).
_ROW_SKOLEM_PREFIX = "\x00__rowvar_"


def _row_skolem(index: int) -> str:
    """A sentinel column name (per row variable) that cannot appear in real
    source. Injected into a parameter frame to skolemize its row variable: if
    the body provably drops it, the body does not preserve that parameter's
    arbitrary caller extras (C-14 Tier 4/5)."""
    return f"{_ROW_SKOLEM_PREFIX}{index}__"


def _frame_has_row_skolem(frame: FrameType) -> bool:
    """True when ``frame`` carries a skolemized row-variable sentinel column.

    The preservation probe models a row variable as a single CLOSED sentinel
    column (``\\x00__rowvar_i__``) — a stand-in for an arbitrary caller extra.
    A predicate-keyed reduction over such a frame could drop a DIFFERENT
    arbitrary extra even when this specific sentinel survives the predicate
    (the regex/dtype/name-pattern can't tell one caller extra from another), so
    its presence — not just the open ``rest`` — is what licenses the pple-rowpoly-not-preserved
    pattern-drop mark."""
    return any(name.startswith(_ROW_SKOLEM_PREFIX) for name in frame.columns)


def _row_var_may_be_dropped(frame: FrameType) -> bool:
    """Gate for the pple-rowpoly-not-preserved pattern-drop mark: this frame admits a caller extra
    that a predicate reduction could silently drop — either an OPEN ``rest``
    (genuine unknown extras) or a skolemized row-variable sentinel (the probe's
    stand-in for one). Closed frames with no sentinel have an exact pinned set,
    so there is nothing a predicate could drop that the sentinel ``lacks``
    probe doesn't already catch by name."""
    return frame.rest is not None or _frame_has_row_skolem(frame)


# Synthetic probe-column name a declared ``drops=`` selector is guaranteed to
# match (a stand-in caller extra that DOES fall in the declared pattern). Like
# the skolem sentinel its name cannot collide with real source.
_DROP_PROBE_PREFIX = "\x00__drop_probe_"


def _declared_drop_probe_columns(drops_node: ast.expr) -> dict[str, ColumnSpec]:
    """Synthetic columns a declared ``drops=`` selector MATCHES, for the
    containment test in ``_reduction_within_declared_drop``.

    The relaxation accepts a body whose reduction removes only columns the
    declared selector matches. Resolving both selectors against the bare skolem
    frame proves the canonical ``df.select(~D)`` / ``df.drop(D)`` (identical
    selectors -> identical match sets), but gives the subset test no teeth for a
    body selector that is merely NARROWER than the declaration. Adding a column
    the DECLARED selector matches makes "removed ⊆ declared_matched" meaningful:
    a body that removes that probe must itself match the declared pattern.

    Synthesises a name for the recognisable NAME-pattern forms
    (``starts_with`` / ``ends_with`` / ``contains`` / ``matches`` / a
    ``pl.col``/``pl.exclude`` regex) and a dtype for the dtype selectors
    (``cs.numeric()`` ...). Selector algebra recurses into operands so each
    contributes its own probe. Unrecognised shapes contribute nothing — the
    test then leans on the identical-selector path only (sound: fewer probes
    just means the relaxation accepts a narrower set of bodies, never a
    broader one). All probe names are NUL-prefixed so they never collide with
    real or sentinel columns."""
    probes: dict[str, ColumnSpec] = {}

    def _walk(node: ast.expr) -> None:
        if isinstance(node, ast.BinOp) and isinstance(node.op, (ast.BitOr, ast.BitAnd, ast.Sub)):
            _walk(node.left)
            _walk(node.right)
            return
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.Invert):
            _walk(node.operand)
            return
        # ``pl.col("^re$")`` / ``pl.exclude("^re$")`` regex and ``cs.matches``
        # patterns: pick a name the regex matches via ``re.search``.
        pattern = _regex_col_pattern(node)
        if pattern is not None:
            name = _name_matching_regex(pattern)
            if name is not None:
                probes[name] = ColumnSpec(dtype=Unknown())
            return
        if not isinstance(node, ast.Call) or not isinstance(node.func, ast.Attribute):
            return
        if not isinstance(node.func.value, ast.Name):
            return
        attr = node.func.attr
        idx = len(probes)
        base = f"{_DROP_PROBE_PREFIX}{idx}__"
        if attr in ("starts_with", "ends_with", "contains"):
            needle = _str_constant(node.args[0]) if node.args else None
            if needle is None:
                return
            if attr == "starts_with":
                probes[f"{needle}{base}"] = ColumnSpec(dtype=Unknown())
            elif attr == "ends_with":
                probes[f"{base}{needle}"] = ColumnSpec(dtype=Unknown())
            else:  # contains
                probes[f"{base}{needle}__"] = ColumnSpec(dtype=Unknown())
            return
        if attr == "matches":
            pat = _str_constant(node.args[0]) if node.args else None
            if pat is not None:
                name = _name_matching_regex(pat)
                if name is not None:
                    probes[name] = ColumnSpec(dtype=Unknown())
            return
        dtype = _probe_dtype_for_selector(attr)
        if dtype is not None:
            probes[base] = ColumnSpec(dtype=dtype)

    _walk(drops_node)
    return probes


def _name_matching_regex(pattern: str) -> str | None:
    """A synthetic column name matched by ``pattern`` (``re.search`` semantics),
    or ``None`` when one cannot be cheaply produced.

    ``cs.matches`` / a ``pl.col`` regex select via ``re.search`` — UNANCHORED.
    The probe must therefore exercise the regex's full interior-match breadth,
    not its implicit-anchoring behaviour, or the containment test in
    ``_reduction_within_declared_drop`` is toothless against a body that matches
    in the INTERIOR (issue #115). Consider an unanchored ``"_internal_"`` against
    a declared ``cs.starts_with("_internal_")``: ``re.search`` also drops
    ``region_internal_flag`` (a non-empty prefix before the match), so the body
    is strictly BROADER than the declaration. A probe like ``"_internal_x"``
    would hide this — it starts with the needle, so ``starts_with`` matches it
    too and ``removed ⊆ declared_matched`` wrongly holds.

    So try INTERIOR-match candidates FIRST: a distinctive non-empty prefix
    (``"zzz"`` / the NUL probe base) ahead of common needles. An unanchored
    pattern matches one of these and lands OUTSIDE a start-anchored declaration,
    exposing the breadth. A ``^``-anchored pattern cannot match an interior
    candidate (``^`` pins the start), so it falls through to the start-anchored
    candidates — preserving the legitimate anchored-body verdict (no false
    positive). Returns the first ``re.search``-match, else ``None``."""
    try:
        rx = re.compile(pattern)
    except re.error:
        return None
    candidates = (
        # Interior-match probes: the match (if any) sits AFTER a distinctive
        # prefix a start-anchored declaration does NOT match. These come first
        # so an unanchored body regex reveals its true breadth.
        f"zzz{_DROP_PROBE_PREFIX}re__",
        "zzz_internal_flag",
        "zzz_tmp_junk",
        "zzz_a_zzz",
        # Start-anchored / generic fallbacks for ``^``-anchored patterns, which
        # cannot match the interior candidates above.
        f"{_DROP_PROBE_PREFIX}re__",
        "tmp_junk",
        "_internal_x",
        "internal_x",
        "a",
        "x_1",
    )
    for cand in candidates:
        if rx.search(cand) is not None:
            return cand
    return None


def _probe_dtype_for_selector(name: str) -> DataType | None:
    """A representative dtype a ``cs.<name>()`` dtype-selector matches, for a
    declared-drop probe column. ``None`` for non-dtype selectors."""
    mapping: dict[str, DataType] = {
        "numeric": Int64(),
        "integer": Int64(),
        "float": Float64(),
        "string": Utf8(),
        "boolean": Boolean(),
        "temporal": Date(),
    }
    return mapping.get(name)


def _reduction_within_declared_drop(
    drop_node: tuple[object, str] | None,
    drops_decl: ast.expr,
    skolem_frame: FrameType,
    sentinel: str,
) -> bool:
    """True when a body reduction provably drops ONLY columns the declared
    ``@rowpoly(..., drops=...)`` selector matches — the precise relaxation of
    pple-rowpoly-not-preserved (C-14 follow-up).

    ``drop_node`` is the ``(select|drop call, method)`` that caused the
    row-variable drop (``None`` when the drop is not attributable to one
    resolvable reduction — then this returns ``False`` and the caller keeps
    flagging). The body must, over a frame augmented with a column the DECLARED
    selector matches:

    1. KEEP the skolem sentinel (an arbitrary caller extra NOT matching the
       declaration must survive), AND
    2. remove ONLY columns the declared selector matches
       (``removed ⊆ declared_matched``).

    Resolving both selectors against the same augmented frame proves the
    canonical ``df.select(~D)`` / ``df.drop(D)`` and any body whose removed set
    is a subset of the declaration's. Anything it cannot resolve (a kwarg /
    expression select arg, an unresolvable selector) returns ``False`` — fall
    back to flagging rather than silently accept. Soundness: the only accepted
    relaxation is "drops a subset of the declared pattern, keeps everything
    else"; a broader/other drop (the sentinel falls in ``removed``, or
    ``removed`` escapes ``declared_matched``) still flags."""
    if drop_node is None:
        return False
    node, method = drop_node
    if not isinstance(node, ast.Call):
        return False

    # Augment with synthetic columns each selector matches so "removed ⊆
    # declared_matched" actually bites. Probes from the DECLARED selector let a
    # NARROWER body drop pass; probes from the BODY's reduction args expose a
    # BROADER body drop — a column the body removes that the declaration does
    # NOT match falls outside ``declared_matched`` and flags. Walking the body
    # args reuses the same recursion (``~D`` recurses into ``D``), so e.g.
    # ``select(~cs.starts_with("_"))`` contributes a ``_*`` probe that
    # ``cs.starts_with("_internal_")`` does not match.
    probes = _declared_drop_probe_columns(drops_decl)
    for arg in node.args:
        probes.update(_declared_drop_probe_columns(arg))
    augmented = copy.copy(skolem_frame)
    augmented.columns = {**skolem_frame.columns, **probes}
    # Drop any stale open ``rest`` so resolution is over a fixed, known set —
    # the relaxation reasons about the enumerable probe + sentinel columns.
    augmented.rest = None
    augmented.absent = frozenset()

    declared_matched = _resolve_selector(drops_decl, augmented)
    if declared_matched is None:
        return False
    declared_set = set(declared_matched)
    # The declaration must not claim to match the sentinel (a non-declared
    # extra) — if it did, the declared pattern is effectively match-all and the
    # relaxation would silence real drops.
    if sentinel in declared_set:
        return False

    all_cols = set(augmented.columns)
    if method == "drop":
        # ``drop(args)`` removes the matched/named set.
        removed = _resolve_drop_targets(node, augmented)
        if removed is None:
            return False
    else:  # select
        # ``select(args)`` keeps the matched/named set; everything else is
        # removed. Only fully-selector/name positional args are resolvable;
        # a kwarg / expression arg makes the kept set uncertain -> bail.
        kept = _resolve_select_kept(node, augmented)
        if kept is None:
            return False
        removed = all_cols - kept
        if sentinel not in kept:
            return False
    if sentinel in removed:
        return False
    return removed <= declared_set


def _resolve_drop_targets(node: ast.Call, frame: FrameType) -> set[str] | None:
    """The column-name set a ``drop(...)`` call removes, or ``None`` if any arg
    is not a resolvable selector / literal name (then the caller bails)."""
    removed: set[str] = set()
    for arg in node.args:
        sel = _resolve_selector(arg, frame)
        if sel is not None:
            removed.update(sel)
            continue
        single = _str_constant(arg)
        multi = _str_list_or_tuple(arg)
        if single is not None:
            removed.add(single)
        elif multi is not None:
            removed.update(multi)
        else:
            return None
    if node.keywords:
        return None
    return removed


def _resolve_select_kept(node: ast.Call, frame: FrameType) -> set[str] | None:
    """The column-name set a ``select(...)`` call keeps, or ``None`` if any arg
    is not a resolvable selector / literal name (a kwarg / expression makes the
    kept set uncertain -> bail so the relaxation does not over-accept)."""
    if node.keywords:
        return None
    kept: set[str] = set()
    for arg in _flatten_column_args(node.args):
        sel = _resolve_selector(arg, frame)
        if sel is not None:
            kept.update(sel)
            continue
        single = _str_constant(arg)
        multi = _str_list_or_tuple(arg)
        if single is not None:
            kept.add(single)
        elif multi is not None:
            kept.update(multi)
        else:
            return None
    return kept


def _check_row_preservation(
    func_node: ast.FunctionDef | ast.AsyncFunctionDef,
    row_var_by_param: dict[str, str],
    input_types: dict[str, FrameType],
    registry: FunctionRegistry | None,
    schema_registry: SchemaRegistry,
    class_registry: ClassRegistry,
    current_class_name: str | None,
    module_consts: dict[str, str | list[str] | int] | None,
    rowpoly_drops: ast.expr | None = None,
) -> list[str]:
    """Verify a ``@rowpoly`` helper preserves each row variable (C-14 Tier 4/5).

    For every (parameter -> row variable) in ``row_var_by_param``, skolemize
    the parameter by injecting a DISTINCT sentinel column, analyze the body
    once, and flag pple-rowpoly-not-preserved for any row variable whose sentinel is PROVABLY
    dropped at a return point (a closed frame lacking it — e.g. an explicit
    ``select`` / ``group_by().agg()``). An open result is not a provable drop,
    so it stays silent (gradual). Distinct sentinels let a join helper confirm
    both sides survive, and name exactly which side is dropped.
    """
    targets = {p: rv for p, rv in row_var_by_param.items() if p in input_types}
    if not targets:
        return []

    skolem_inputs = dict(input_types)
    skolem_of: dict[str, str] = {}  # param -> its sentinel column name
    for index, param in enumerate(sorted(targets)):
        base = input_types[param]
        sentinel = _row_skolem(index)
        if sentinel in base.columns:
            continue
        frame = copy.copy(base)
        frame.columns = {**base.columns, sentinel: ColumnSpec(dtype=Unknown())}
        skolem_inputs[param] = frame
        skolem_of[param] = sentinel
    if not skolem_of:
        return []

    # Throwaway pass: its errors/warnings duplicate the real pass and are
    # discarded; we only read the return frames.
    probe = FunctionBodyAnalyzer(
        skolem_inputs,
        [],
        registry,
        schema_registry,
        warnings=[],
        class_registry=class_registry,
        current_class_name=current_class_name,
        module_consts=module_consts,
    )
    for stmt in func_node.body:
        probe.visit(stmt)

    return_frames = probe.return_frames
    if not return_frames and probe.return_type is not None:
        return_frames = [(func_node.lineno, probe.return_type)]

    # A predicate-keyed reduction (regex / dtype / name-pattern select|drop)
    # over the open frame is invisible to the sentinel probe — the sentinel
    # need not match the predicate, so it survives while a real caller extra
    # that DOES match is dropped. ``row_var_dropped`` flags that structurally
    # (set in ``_infer_select_call`` / ``_infer_drop_call``, sticky via
    # ``_lazy_like``). Such a return is a provable non-preservation for EVERY
    # row variable: the reduction predicate can't tell one caller's extras from
    # another's, so any param's extras could fall on the dropped side.
    errors: list[str] = []
    for param, sentinel in skolem_of.items():
        row_var = targets[param]
        for lineno, frame in return_frames:
            if frame is None:
                continue
            dropped_by_name = frame.lacks(sentinel)
            dropped_by_pattern = frame.row_var_dropped
            # @rowpoly ``drops=`` relaxation (C-14 follow-up): a PATTERN drop
            # the helper explicitly DECLARED is accepted when the body's
            # reduction provably removes only columns matching the declaration
            # (and keeps the sentinel). A by-name drop (closed frame missing the
            # sentinel) is NOT relaxed — ``drops=`` declares a pattern, not a
            # licence to drop everything. Soundness lives in
            # ``_reduction_within_declared_drop``: a broader/other drop still
            # flags, and an unattributable / unresolvable reduction bails to
            # flagging.
            if (
                rowpoly_drops is not None
                and dropped_by_pattern
                and not dropped_by_name
                and _reduction_within_declared_drop(
                    frame.row_var_drop_node,
                    rowpoly_drops,
                    skolem_inputs[param],
                    sentinel,
                )
            ):
                continue
            if dropped_by_name or dropped_by_pattern:
                if dropped_by_pattern and not dropped_by_name:
                    detail = (
                        f"the frame returned at line {lineno} is produced by a "
                        f"column-reducing select/drop keyed by a pattern or selector "
                        f"(regex / dtype / name-pattern), which could drop a caller "
                        f"extra that happens to match. Keep every column (an "
                        f"all-columns form like pl.all() / cs.all(), or reduce by "
                        f"explicit known names only)"
                    )
                else:
                    detail = (
                        f"the frame returned at line {lineno} provably drops it. A "
                        f"row-polymorphic helper must keep every column of '{param}' "
                        f"(use with_columns / pl.all() rather than selecting a fixed set)"
                    )
                errors.append(
                    tag(
                        ROWPOLY_NOT_PRESERVED,
                        f"@rowpoly: helper does not preserve row variable '{row_var}' "
                        f"(parameter '{param}') — {detail}, or remove '{row_var}' "
                        f"from @rowpoly.",
                    )
                )
                break  # one diagnostic per row variable
    return errors


def _imported_rowpoly_preservation(
    func_node: ast.FunctionDef | ast.AsyncFunctionDef,
    signature: FunctionSignature,
    registry: FunctionRegistry,
    schema_registry: SchemaRegistry,
) -> list[str] | None:
    """Establish the pple-rowpoly-not-preserved preservation guarantee for an IMPORTED @rowpoly
    helper at registration time (issue #112).

    A same-module @rowpoly helper's preservation is verified when its own file
    is analyzed; an imported helper is parsed for its signature only, so the
    call site would otherwise trust the @rowpoly marker without ever checking
    that the body keeps the row variable. This runs that check once, on the
    imported def, reusing ``_check_row_preservation`` (never reimplementing the
    drop logic).

    Returns:
        ``None``         — not a row-poly helper / nothing to verify, so the
                           call site behaves as before (no gating).
        ``[]``           — provably preserves: thread precisely (no regression
                           to the c318e03 win).
        non-empty ``[]`` — the pple-rowpoly-not-preserved drop strings: the call site must NOT
                           thread and surfaces pplw-rowpoly-not-threaded instead.

    Soundness: if preservation can't be ESTABLISHED (the helper has a row
    variable but its parameter schemas don't resolve to frame types, so the
    skolem probe can't run), return a non-empty marker so the call site
    DEGRADES rather than trusting — favouring a false negative's absence over a
    false claim. A genuinely-preserving helper whose schemas DO resolve still
    returns ``[]`` and threads (bounded false-positive risk).

    Runs a single, non-recursive skolem probe over the imported body. The
    caller memoizes the result on ``FunctionInfo`` (computed once per import),
    and the probe shares ``registry`` whose ``analyzing`` re-entrancy set
    guards any helper-of-helper inlining against cycles.
    """
    # Build the (parameter -> row variable) map exactly as analyze_function
    # does: the keyword form (Tier 5) names them; the positional form (Tier 4)
    # binds the single shared variable to the sole frame parameter (a
    # multi-param positional @rowpoly is the unchecked R1 # R2 case).
    param_row_vars = _rowpoly_param_row_vars(func_node)
    if param_row_vars:
        row_var_by_param = param_row_vars
        # ``drops=`` with the per-param keyword form is deferred (see
        # ``_rowpoly_drops``); only the positional form arms the relaxation.
        drops_decl: ast.expr | None = None
    else:
        shared = _rowpoly_row_var(func_node)
        if shared is None:
            return None  # not @rowpoly — no threading to gate
        frame_params = list(signature.parameters)
        if len(frame_params) != 1:
            # Positional @rowpoly with !=1 frame parameter is never threaded
            # at the call site (mirrors _infer_function_call_type), so there
            # is nothing to gate.
            return None
        row_var_by_param = {frame_params[0]: shared}
        drops_decl = _rowpoly_drops(func_node)

    # input_types are the imported helper's OWN declared parameter schemas,
    # resolved against the merged schema_registry (which already carries the
    # imported module's schemas).
    input_types: dict[str, FrameType] = {
        name: frame for name, (_idx, frame) in signature.parameters.items()
    }
    if not any(p in input_types for p in row_var_by_param):
        # The row-variable parameter's schema didn't resolve to a frame type,
        # so the skolem probe can't establish preservation. DEGRADE: do not
        # trust the marker.
        return [
            tag(
                ROWPOLY_NOT_THREADED,
                f"@rowpoly: could not verify that imported helper '{func_node.name}' "
                f"preserves its row variable (its parameter schema did not resolve "
                f"to a frame type across modules).",
            )
        ]

    # No class context: imported helpers resolved here are top-level module
    # functions (collect_imported_function_defs only follows top-level defs).
    return _check_row_preservation(
        func_node,
        row_var_by_param,
        input_types,
        registry,
        schema_registry,
        ClassRegistry(),
        None,
        None,
        rowpoly_drops=drops_decl,
    )


def analyze_function(
    func_node: ast.FunctionDef | ast.AsyncFunctionDef,
    registry: FunctionRegistry | None = None,
    schema_registry: SchemaRegistry | None = None,
    class_registry: ClassRegistry | None = None,
    current_class_name: str | None = None,
    module_consts: dict[str, str | list[str] | int] | None = None,
    collect_trace: bool = False,
) -> FunctionAnalysis | None:
    """Analyze a single function definition."""
    schema_registry = schema_registry or SchemaRegistry()
    class_registry = class_registry or ClassRegistry()
    trace_events: list[TraceEvent] | None = [] if collect_trace else None
    input_types: dict[str, FrameType] = {}
    declared_return: FrameType | None = None
    errors: list[str] = []
    warnings: list[str] = []
    has_df_annotation = False
    bare_return_head: str | None = None
    unresolved_schemas: list[str] = []

    # Schema names already flagged pple-broken-schema-annotation (issue #69): a schema whose
    # ``Annotated`` field arity provably crashes pandera is reported once
    # per function, however many annotation sites reference it. Shared with
    # the body analyzer below. ``degraded_schemas_reported`` is the same
    # dedup contract for pplw-unrecognized-annotation (issue #77: unrecognized field annotations
    # degraded to Unknown-dtype columns).
    broken_schemas_reported: set[str] = set()
    degraded_schemas_reported: set[str] = set()

    _frame_aliases = schema_registry.frame_aliases

    def _note_schema_reference(annotation: ast.expr) -> None:
        schema_name = frame_annotation_schema_name(annotation, _frame_aliases)
        if schema_name is None:
            return
        if schema_name not in broken_schemas_reported:
            error = _schema_definition_error(schema_name, schema_registry)
            if error is not None:
                broken_schemas_reported.add(schema_name)
                errors.append(error)
        if schema_name not in degraded_schemas_reported:
            warning = _schema_definition_warning(schema_name, schema_registry)
            if warning is not None:
                degraded_schemas_reported.add(schema_name)
                warnings.append(warning)

    # Extract input parameter types
    # Frame-typed param -> annotation Span (Batch B, Request 4): the
    # "relax the param" helper location for a pple-undeclared-column fix.
    param_annotation_spans: dict[str, Span] = {}
    for arg in func_node.args.args:
        if arg.annotation:
            if _annotation_declares_frame(arg.annotation, schema_registry):
                has_df_annotation = True
                _note_schema_reference(arg.annotation)
                frame_type, parse_error = _resolve_declared_type(arg.annotation, schema_registry)
                if frame_type is not None:
                    input_types[arg.arg] = frame_type
                    if frame_type.schema_name is not None:
                        param_annotation_spans[arg.arg] = Span.from_node(arg.annotation)
                elif parse_error:
                    errors.append(f"Parameter '{arg.arg}': {parse_error}")
            else:
                schema_name = frame_annotation_schema_name(arg.annotation, _frame_aliases)
                if schema_name is not None:
                    has_df_annotation = True
                    unresolved_schemas.append(schema_name)
                else:
                    # Bare ``pl.DataFrame`` / ``pl.LazyFrame`` (ADR-0006):
                    # the user declared a frame without a schema — bind an
                    # empty OPEN frame and check what the body determines.
                    bare_head = bare_frame_annotation(arg.annotation)
                    if bare_head is not None:
                        has_df_annotation = True
                        input_types[arg.arg] = FrameType(
                            {},
                            rest=RowVar(arg.arg),
                            is_lazy=bare_head == "LazyFrame",
                        )

    # "Relax the param" correlation (Batch B, Request 4): map a frame's
    # ``schema_name`` to the (param_name, annotation Span) of the parameter
    # it was bound from — but ONLY when exactly one frame-typed parameter
    # carries that schema. With a duplicate schema across params the source
    # param is ambiguous, so the helper fields are soundly omitted.
    relax_counts: dict[str, int] = {}
    for param_name in param_annotation_spans:
        schema = input_types[param_name].schema_name
        if schema is not None:
            relax_counts[schema] = relax_counts.get(schema, 0) + 1
    param_relax_info: dict[str, tuple[str, Span]] = {}
    for param_name, span in param_annotation_spans.items():
        schema = input_types[param_name].schema_name
        if schema is not None and relax_counts.get(schema) == 1:
            param_relax_info[schema] = (param_name, span)

    # Extract return type
    if func_node.returns:
        if _annotation_declares_frame(func_node.returns, schema_registry):
            has_df_annotation = True
            _note_schema_reference(func_node.returns)
            declared_return, parse_error = _resolve_declared_type(
                func_node.returns, schema_registry, with_field_spans=True
            )
            if parse_error:
                errors.append(f"Return type: {parse_error}")
        else:
            schema_name = frame_annotation_schema_name(func_node.returns, _frame_aliases)
            if schema_name is not None:
                has_df_annotation = True
                unresolved_schemas.append(schema_name)
            else:
                bare_return_head = bare_frame_annotation(func_node.returns)
                if bare_return_head is not None:
                    # A bare frame return opts the function in. It makes
                    # no SCHEMA claim (no could-not-infer error), but the
                    # eager/lazy bit is a real contract (ADR-0006
                    # amendment) — checked after body analysis below.
                    has_df_annotation = True

    # If no DataFrame annotations found, skip this function
    if not has_df_annotation:
        return None

    # Surface unresolved-schema names so the user sees the file isn't
    # being silently skipped because of a missing import. Deduplicate to
    # one warning per name.
    for name in dict.fromkeys(unresolved_schemas):
        if "." in name:
            # Module-qualified reference (``DataFrame[mod.Schema]``) that
            # didn't resolve through a project-local plain import.
            module, attr = name.rsplit(".", 1)
            hint = (
                f"schema '{name}' referenced in annotation but not found. "
                f"Qualified references resolve through a top-level "
                f"`import {module}` of a project-local module defining "
                f"'{attr}'. Stdlib/third-party imports aren't followed, "
                f"and nested classes aren't supported."
            )
        elif name in schema_registry.failed_imports:
            # The import exists — saying "import it" would be confusing.
            # Name the unresolved statement and how roots are detected.
            hint = (
                f"schema '{name}' referenced in annotation but not found: "
                f"`{schema_registry.failed_imports[name]}` did not resolve to a "
                f"project-local file. The project root is detected via "
                f"pyproject.toml/setup.py/setup.cfg or a .git directory "
                f"(`src/` layout supported); stdlib/third-party imports "
                f"aren't followed."
            )
        else:
            hint = (
                f"schema '{name}' referenced in annotation but not found. "
                f"Define it in this module, or import it from a project-local "
                f"module via `from <module> import {name}`. "
                f"Stdlib/third-party imports aren't followed."
            )
        warnings.append(tag(UNKNOWN_SCHEMA, hint))

    if trace_events is not None:
        for param_name, frame_type in input_types.items():
            trace_events.append(
                TraceEvent(
                    lineno=func_node.lineno,
                    col=func_node.col_offset,
                    label=f"param {param_name}",
                    result=frame_type.render(),
                )
            )

    # Analyze function body with registry
    body_analyzer = FunctionBodyAnalyzer(
        input_types,
        errors,
        registry,
        schema_registry,
        warnings=warnings,
        class_registry=class_registry,
        current_class_name=current_class_name,
        module_consts=module_consts,
        reported_broken_schemas=broken_schemas_reported,
        reported_degraded_schemas=degraded_schemas_reported,
        trace=trace_events,
        param_relax_info=param_relax_info,
    )
    for stmt in func_node.body:
        body_analyzer.visit(stmt)

    # Bare frame return annotations check ONLY the eager/lazy bit
    # (ADR-0006 amendment): returning a LazyFrame where ``->
    # pl.DataFrame`` is declared (or vice versa) is a real bug; an
    # uninferable body stays silent — no schema was claimed.
    if bare_return_head is not None and body_analyzer.return_type is not None:
        expected_lazy = bare_return_head == "LazyFrame"
        if body_analyzer.return_type.is_lazy != expected_lazy:
            actual_kind = "LazyFrame" if body_analyzer.return_type.is_lazy else "DataFrame"
            fix = (
                ".collect() before returning"
                if body_analyzer.return_type.is_lazy
                else ".lazy() before returning"
            )
            body_analyzer.errors.append(
                tag(
                    EAGER_LAZY_MISMATCH,
                    f"Return type annotated bare pl.{bare_return_head} but inferred "
                    f"{actual_kind}[...]; {fix}.",
                )
            )

    # Row polymorphism (C-14 Tier 4/5): a @rowpoly helper must preserve each
    # row variable. Build the (parameter -> row variable) map to verify:
    # per-parameter keyword form (Tier 5) names them directly; the positional
    # form (Tier 4) binds the single shared variable to the sole frame param
    # (a multi-param positional @rowpoly("R") is the ill-defined R1 # R2 case
    # and is left unchecked).
    if declared_return is not None:
        param_row_vars = _rowpoly_param_row_vars(func_node)
        if param_row_vars:
            row_var_by_param = param_row_vars
            # ``drops=`` with the per-param keyword form is deferred; only the
            # positional ``@rowpoly("R", drops=...)`` arms the relaxation.
            drops_decl: ast.expr | None = None
        else:
            shared = _rowpoly_row_var(func_node)
            row_var_by_param = (
                {next(iter(input_types)): shared}
                if shared is not None and len(input_types) == 1
                else {}
            )
            drops_decl = _rowpoly_drops(func_node)
        if row_var_by_param:
            body_analyzer.errors.extend(
                _check_row_preservation(
                    func_node,
                    row_var_by_param,
                    input_types,
                    registry,
                    schema_registry,
                    class_registry,
                    current_class_name,
                    module_consts,
                    rowpoly_drops=drops_decl,
                )
            )

    # Methods report class-qualified names so two classes' same-named
    # methods stay distinguishable in output and in the name->line
    # tables. Call-resolution registries keep the bare name.
    qualified_name = (
        f"{current_class_name}.{func_node.name}"
        if current_class_name is not None
        else func_node.name
    )
    return FunctionAnalysis(
        name=qualified_name,
        lineno=func_node.lineno,
        end_lineno=func_node.end_lineno or func_node.lineno,
        input_types=input_types,
        declared_return_type=declared_return,
        inferred_return_type=body_analyzer.return_type,
        errors=body_analyzer.errors,
        warnings=body_analyzer.warnings,
        trace=trace_events if trace_events is not None else [],
        return_frames=body_analyzer.return_frames,
        row_var=_rowpoly_row_var(func_node),
        param_row_vars=_rowpoly_param_row_vars(func_node),
        rowpoly_drops=_rowpoly_drops(func_node),
    )


def _collect_module_consts(tree: ast.Module) -> dict[str, str | list[str] | int]:
    """Collect top-level ``NAME = "lit"`` / ``NAME = ["a", "b"]`` / ``N = 1``
    constants.

    Only single-``Name``-target ``Assign`` / ``AnnAssign`` statements whose
    value is a string constant, a list/tuple of string constants, or an int
    literal (bools excluded) are recorded. These feed constant resolution
    for column-spec arguments (``join(on=KEY)``, ``unpivot(on=ON_COLS)``,
    ...) and int-valued call args (rolling ``min_samples``/``window_size``/
    ``ddof``; backlog B-5).
    """
    consts: dict[str, str | list[str] | int] = {}
    for node in tree.body:
        target: ast.expr | None = None
        value: ast.expr | None = None
        if isinstance(node, ast.Assign) and len(node.targets) == 1:
            target = node.targets[0]
            value = node.value
        elif isinstance(node, ast.AnnAssign):
            target = node.target
            value = node.value
        if not isinstance(target, ast.Name) or value is None:
            continue
        const_val: str | list[str] | int | None = _str_constant(value)
        if const_val is None:
            const_val = _str_list_or_tuple(value)
        if const_val is None:
            const_val = _int_literal(value)
        if const_val is not None:
            consts[target.id] = const_val
        else:
            # Rebinding the name to a non-constant at module level drops
            # any earlier constant — we can't tell which value wins.
            consts.pop(target.id, None)
    return consts


def _collect_all_funcs(
    stmts: list[ast.stmt],
    class_name: str | None,
    module_funcs: list[ast.FunctionDef | ast.AsyncFunctionDef],
    class_methods: list[tuple[str, ast.FunctionDef | ast.AsyncFunctionDef]],
    func_to_class: dict[int, str | None],
    class_bases: dict[str, list[str]],
    class_nodes: dict[str, ast.ClassDef],
) -> None:
    """Recursively collect all function nodes from a statement list.

    Handles ``async def``, functions inside compound statements (``if``,
    ``try``, ``with``, ``for``, ``while``), and closures (def inside def).
    The class context propagates through compound statements so methods
    defined inside an ``if`` at class body level are still tagged as methods.
    Closures reset the class context to ``None`` — they are treated as
    independent module-level functions for analysis purposes (issue #99).
    ``class_bases`` records each class's local (``ast.Name``) base classes so
    inherited instance attributes resolve along the MRO (issue #105);
    ``class_nodes`` records each ClassDef so its body can be scanned for
    frame-typed attribute declarations (issue #108).
    """
    for node in stmts:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            if class_name is not None:
                class_methods.append((class_name, node))
                func_to_class[id(node)] = class_name
            else:
                module_funcs.append(node)
                func_to_class[id(node)] = None
            # Recurse into function body — closures lose any class context
            _collect_all_funcs(
                node.body,
                None,
                module_funcs,
                class_methods,
                func_to_class,
                class_bases,
                class_nodes,
            )
        elif isinstance(node, ast.ClassDef):
            class_bases[node.name] = [b.id for b in node.bases if isinstance(b, ast.Name)]
            class_nodes[node.name] = node
            _collect_all_funcs(
                node.body,
                node.name,
                module_funcs,
                class_methods,
                func_to_class,
                class_bases,
                class_nodes,
            )
        else:
            # Compound statements: propagate the current class context.
            # iter_child_nodes yields both stmt children and non-stmt nodes
            # like ExceptHandler; collect stmts from each.
            child_stmts: list[ast.stmt] = []
            for child in ast.iter_child_nodes(node):
                if isinstance(child, ast.stmt):
                    child_stmts.append(child)
                elif hasattr(child, "body"):
                    # ExceptHandler, match_case, etc.
                    body = getattr(child, "body", None)
                    if isinstance(body, list):
                        child_stmts.extend(s for s in body if isinstance(s, ast.stmt))
            if child_stmts:
                _collect_all_funcs(
                    child_stmts,
                    class_name,
                    module_funcs,
                    class_methods,
                    func_to_class,
                    class_bases,
                    class_nodes,
                )


def analyze_source(
    source: str, file_path: Path | None = None, collect_trace: bool = False
) -> list[FunctionAnalysis]:
    """
    Analyze Python source code for DataFrame type annotations.

    Uses a 3-pass approach:
    1. Collect all function AST nodes
    2. Build registry with signatures (typed) and nodes (all)
    3. Analyze function bodies with registry for call resolution

    Args:
        source: Python source code as a string
        file_path: Optional path of the file the source came from.
            When provided, ``from <module> import <Schema>`` statements
            are followed on disk so schemas defined in sibling/related
            project files are resolvable. Without it, only schemas
            defined in ``source`` itself are visible (legacy behaviour
            for tests that pass raw strings).

    Returns:
        List of FunctionAnalysis results for functions with
        ``DataFrame[Schema]`` / ``LazyFrame[Schema]`` annotations
    """
    tree = ast.parse(source, filename=str(file_path) if file_path is not None else "<unknown>")

    # Pass 0: Collect Pandera DataFrameModel schemas — from this module
    # plus any project-local modules it imports from.
    if file_path is not None:
        schema_registry = collect_schemas_with_imports(tree, file_path)
    else:
        schema_registry = collect_schemas(tree)

    # Module-level string(-list) constants for column-spec resolution.
    module_consts = _collect_module_consts(tree)

    # Pass 1: Collect all function nodes (including async def, nested in
    # compound statements, and closures) so none are silently skipped (issue #99).
    module_funcs: list[ast.FunctionDef | ast.AsyncFunctionDef] = []
    class_methods: list[tuple[str, ast.FunctionDef | ast.AsyncFunctionDef]] = []
    func_to_class: dict[int, str | None] = {}
    class_bases: dict[str, list[str]] = {}
    class_nodes: dict[str, ast.ClassDef] = {}
    _collect_all_funcs(
        tree.body, None, module_funcs, class_methods, func_to_class, class_bases, class_nodes
    )

    # Pass 2: Build the function and class registries.
    registry = FunctionRegistry()
    class_registry = ClassRegistry()
    class_registry.class_bases = class_bases
    for func_node in module_funcs:
        signature = _extract_function_signature(func_node, schema_registry)
        info = FunctionInfo(
            name=func_node.name,
            node=func_node,
            signature=signature,
            inferred_returns={},
        )
        registry.register(info)
    for class_name, func_node in class_methods:
        signature = _extract_function_signature(func_node, schema_registry)
        info = FunctionInfo(
            name=func_node.name,
            node=func_node,
            signature=signature,
            inferred_returns={},
        )
        class_registry.register_method(class_name, info)
    # Project-local imported helpers (row-poly follow-up #1): a typed helper
    # ``from <module> import f`` is registered under the name it's bound as so
    # a call ``f(...)`` resolves its DataFrame[Schema] return (and threads its
    # @rowpoly row variables) exactly like a same-module helper, instead of
    # degrading to pplw-unknown-function / "could not infer return type". Only ADDS names a
    # local def hasn't already claimed — a same-module function shadows the
    # import (Python name binding). The schema_registry already carries the
    # imported module's schemas (collect_schemas_with_imports), so the
    # helper's annotation resolves against real dtypes. Stdlib / third-party /
    # unresolvable imports never reach here, so they stay on the pplw-unknown-function path.
    if file_path is not None:
        for bound_name, imported_func in collect_imported_function_defs(tree, file_path).items():
            if bound_name in registry.functions:
                continue
            imported_sig = _extract_function_signature(imported_func, schema_registry)
            if imported_sig is None:
                # No frame-typed signature — leave it to the pplw-unknown-function path
                # rather than registering an untyped node whose body lives in
                # another file (the body analyzer can only inline same-file
                # nodes safely).
                continue
            # Issue #112: threading an imported @rowpoly helper requires the
            # pple-rowpoly-not-preserved preservation guarantee, which only fires in the helper's
            # OWN file. Establish it here, on the imported def, so the call
            # site can refuse to thread a helper that provably drops the row
            # variable (rather than trusting the marker). Memoized once per
            # import on FunctionInfo.
            preservation = _imported_rowpoly_preservation(
                imported_func, imported_sig, registry, schema_registry
            )
            registry.register(
                FunctionInfo(
                    name=bound_name,
                    node=imported_func,
                    signature=imported_sig,
                    inferred_returns={},
                    imported=True,
                    rowpoly_preservation=preservation,
                )
            )
    # Frame-typed instance attributes declared anywhere in the class body
    # (__init__ assignment, class-level / @dataclass field annotation,
    # @property return) — issues #104/#108.
    for class_name, class_node in class_nodes.items():
        class_registry.class_attrs[class_name] = _collect_class_attr_frames(
            class_node, schema_registry
        )

    # Pass 3: Analyze each function/method body with the registries.
    func_nodes = module_funcs + [m for _, m in class_methods]
    source_lines = source.splitlines()
    results: list[FunctionAnalysis] = []
    # Module-level functions skipped by the signature gate (frame-untyped:
    # ``def main() -> None:`` / ``def helper():``). Their bodies are still
    # analyzed for the provable-error subset (issue #110) once the registries
    # are built, but only when they seed a local from a statically-known frame.
    untyped_module_funcs: list[ast.FunctionDef | ast.AsyncFunctionDef] = []
    for func_node in func_nodes:
        analysis = analyze_function(
            func_node,
            registry,
            schema_registry,
            class_registry=class_registry,
            current_class_name=func_to_class.get(id(func_node)),
            module_consts=module_consts,
            collect_trace=collect_trace,
        )
        if analysis:
            def_line = (
                source_lines[func_node.lineno - 1]
                if 0 < func_node.lineno <= len(source_lines)
                else ""
            )
            analysis.suppressed_codes = parse_type_ignore(def_line)
            results.append(analysis)
        elif func_to_class.get(id(func_node)) is None:
            # ``analyze_function`` returned None ⇒ no frame-typed signature.
            # Only module-level functions/closures are covered here; class
            # methods stay out of scope (``self``/``cls`` and class-body
            # bindings are deferred — see docs/backlog.md).
            untyped_module_funcs.append(func_node)

    # Pass 4 (issue #110): out-of-function scopes. The same body analyzer that
    # flags pple-column-not-found / dtype misuse inside typed functions is run over additional
    # scopes, seeded ONLY from provably-known frames (a typed same-module call's
    # closed return, ``Schema.validate(...)``, or a ``pl.DataFrame`` literal).
    # No new diagnostic codes — soundness comes for free from the analyzer:
    # column-not-found fires only on a provably CLOSED frame, so an open /
    # unknown receiver stays silent. Class bodies remain deferred.
    results.extend(
        _analyze_out_of_function_scopes(
            tree,
            untyped_module_funcs,
            registry,
            schema_registry,
            class_registry,
            module_consts,
            source_lines,
        )
    )

    return results


def _analyze_out_of_function_scopes(
    tree: ast.Module,
    untyped_module_funcs: list[ast.FunctionDef | ast.AsyncFunctionDef],
    registry: FunctionRegistry,
    schema_registry: SchemaRegistry,
    class_registry: ClassRegistry,
    module_consts: dict[str, str | list[str] | int],
    source_lines: list[str],
) -> list[FunctionAnalysis]:
    """Analyze statements outside any frame-typed function signature (issue #110).

    Two scopes are covered, both producing ``declared_return_type=None``
    ``FunctionAnalysis`` entries (so the checker just surfaces the body
    analyzer's errors — no return-type contract is claimed):

    * ``<module>`` — module top-level statements plus the top-level compound
      blocks that contain them (``if __name__ == "__main__":`` and any other
      top-level ``if`` / ``for`` / ``with`` / ``try``). One body analyzer is
      driven over ``tree.body`` in source order, so a name bound from a typed
      call (``src = get_kv()``) is visible to the later statements and the
      guard block, exactly like the module-level const machinery.

    * one entry per frame-untyped module-level function (``def main() -> None:``)
      whose body assigns locals from typed calls / literals — analyzed with an
      empty seed so only statically-known receivers are checked.

    **Errors only.** These scopes surface the PROVABLE-runtime-error subset the
    issue targets (missing-column references, dtype misuse — all `pple-*` codes
    the in-function analyzer already emits on a CLOSED frame). Advisory `pplw-*`
    warnings
    (unknown-function-return, unmodeled-method, ...) are intentionally NOT
    propagated from here: they are imprecision notes, not provable failures, and
    raising them on every file's top-level driver statements would be noise
    beyond the issue's scope. Soundness is inherited from the analyzer — a
    missing-column error fires only on a provably closed frame, so an open /
    unknown receiver stays silent.

    Class bodies and class methods are intentionally out of scope (deferred —
    see docs/backlog.md C-15). The no-op ``visit_FunctionDef`` /
    ``visit_ClassDef`` on ``FunctionBodyAnalyzer`` keep the module pass from
    spilling into nested definitions, which are analyzed independently.
    """
    extra: list[FunctionAnalysis] = []

    # --- module top level + top-level compound blocks --------------------
    module_errors: list[str] = []
    module_analyzer = FunctionBodyAnalyzer(
        {},
        module_errors,
        registry,
        schema_registry,
        warnings=[],  # advisory warnings are dropped (see docstring)
        class_registry=class_registry,
        current_class_name=None,
        module_consts=module_consts,
    )
    for stmt in tree.body:
        # Nested defs/classes are skipped by the analyzer's no-op visitors,
        # but import / assignment / expression / compound statements all flow
        # through, building the top-level environment as they go.
        module_analyzer.visit(stmt)

    if module_errors:
        # Anchor the synthetic entry at the first executable top-level
        # statement — skipping the module docstring, ``__future__`` /
        # ordinary imports, and the def/class definitions (reported under
        # their own names) — so the CLI's "(line N)" points into the module
        # pipeline rather than the file header.
        anchor_line = 1
        for index, stmt in enumerate(tree.body):
            if isinstance(
                stmt,
                (
                    ast.Import,
                    ast.ImportFrom,
                    ast.FunctionDef,
                    ast.AsyncFunctionDef,
                    ast.ClassDef,
                ),
            ):
                continue
            # Leading bare string expression = module docstring.
            if (
                index == 0
                and isinstance(stmt, ast.Expr)
                and isinstance(stmt.value, ast.Constant)
                and isinstance(stmt.value.value, str)
            ):
                continue
            anchor_line = stmt.lineno
            break
        extra.append(
            FunctionAnalysis(
                name="<module>",
                lineno=anchor_line,
                end_lineno=tree.body[-1].end_lineno or anchor_line if tree.body else anchor_line,
                input_types={},
                declared_return_type=None,
                inferred_return_type=None,
                errors=module_errors,
            )
        )

    # --- frame-untyped module-level functions ----------------------------
    for func_node in untyped_module_funcs:
        fn_errors: list[str] = []
        fn_analyzer = FunctionBodyAnalyzer(
            {},
            fn_errors,
            registry,
            schema_registry,
            warnings=[],  # advisory warnings are dropped (see docstring)
            class_registry=class_registry,
            current_class_name=None,
            module_consts=module_consts,
        )
        for stmt in func_node.body:
            fn_analyzer.visit(stmt)
        if fn_errors:
            def_line = (
                source_lines[func_node.lineno - 1]
                if 0 < func_node.lineno <= len(source_lines)
                else ""
            )
            extra.append(
                FunctionAnalysis(
                    name=func_node.name,
                    lineno=func_node.lineno,
                    end_lineno=func_node.end_lineno or func_node.lineno,
                    input_types={},
                    declared_return_type=None,
                    inferred_return_type=fn_analyzer.return_type,
                    errors=fn_errors,
                    suppressed_codes=parse_type_ignore(def_line),
                )
            )

    return extra
