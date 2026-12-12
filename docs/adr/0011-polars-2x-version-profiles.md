# ADR-0011: Support polars 1.x and 2.x via Version Profiles

- **Status**: Accepted (implemented)
- **Date**: 2026-11-13
- **Deciders**: @negotetsu
- **Amends**: ADR-0001 (Decision 1 "support Polars 1.x only" and Decision 3
  "the detected version does not feed analyzer dispatch")
- **Issue**: #163

## Context

polars 2.0 shipped on 2026-10-06 (2.1.0 on 2026-10-25). ADR-0001 scoped
polypolarism to polars 1.x and parked a name-only `PolarsProfile` scaffold
for the day a real divergence appeared.

Running the corpus against polars 2.1.0 showed the static suite itself is
version-agnostic (the analyzer never imports polars), but the runtime
differential harness found five static/runtime disagreements, and a
systematic probe (polars 1.44.2 vs 2.1.0, every modeled dtype through every
modeled operation, the supertype / `is_in` / cast matrices, the Decimal
arithmetic matrix) found more. They are *semantic* differences under
identical source text, so no alias table can absorb them:

| Area | polars 1.x | polars 2.x |
|---|---|---|
| signed (≤64-bit) × `UInt64` supertype | Float64 | Int128 |
| `is_in` coercion | int/float interchangeable; naive/aware Datetime OK | strict: int vs float, Decimal vs float, naive vs aware raise; Decimal vs int OK |
| `struct.rename_fields` count mismatch | truncates / ignores extras | SchemaError |
| `std` / `rolling_std` on Duration | Duration | InvalidOperationError |
| `log`/`log10`/`log1p`/`exp` on String, temporal, Categorical, Null | Float64 (cast) | InvalidOperationError |
| `entropy` | accepts temporal/Categorical, rejects Boolean | the reverse |
| Boolean `&`/`\|`/`^` integer | integer bitwise | ComputeError |
| Decimal `round`/`floor`/`ceil` | dtype kept | precision +1 (capped at 38) when a carry is possible |
| Decimal `//`, `%` | InvalidOperationError | Decimal(38, s) |
| String + Decimal | String concat | InvalidOperationError |
| `cum_min`/`cum_max` on String/Binary | InvalidOperationError | dtype kept |
| casts num→Categorical/Enum, Categorical/Enum→int, scalar→List, String→temporal | allowed | structural error (both strict modes) |
| Struct × numeric arithmetic | one dtype for the whole struct | per-field supertype; non-numeric fields raise |
| `concat(how="horizontal", strict=False)` | pads | ValueError |
| grouped `product` on UInt128 (`agg` / `over`) | rust panic | panic through 2.1.0, fixed in 2.2.0 — modeled as valid |
| grouped `sum` on Date / Datetime / Time | all-null column | all-null through 2.1.0; InvalidOperationError since 2.2.0 |
| `quantile` on Boolean | select raises; grouped yields all-null Boolean | same through 2.1.0; Float64 in expression contexts (select / agg / over) since 2.2.0 — frame-level `DataFrame.quantile` still yields all-null Boolean |
| `str.from_code_point` (integer → String), `bin.find` / `bin.find_many` | AttributeError | added in 2.2.0 (absent under 1.x: `pple-removed-api`) |
| ~40 deprecated methods / kwargs (`melt`, `with_row_count`, `cat.get_categories`, `join(join_nulls=)`, `how="outer"`, `rolling_*(min_periods=)` …) | work | `AttributeRemovedError` / `ArgumentRemovedError` |

pandera changed independently: 0.36 (unionai-oss/pandera#2625) stopped
requiring defaulted parameters in `Annotated[pl.<Dtype>, ...]` metadata, and
polars 2.0 dropped `pl.Array(width=)` and `pl.Categorical(ordering=)`, so the
`pple-broken-schema-annotation` arity rule depends on *both* versions
(probed: polars {1.44, 2.1} × pandera {0.33, 0.35, 0.36}).

Both majors will coexist in user code for a long time, so dropping 1.x
would turn every one of these cells into a silent wrong verdict for the
majority of current users.

## Decision

1. **Support polars 1.x (≥ 1.37, ADR-0004) and 2.x.** `POLARS_LATEST_KNOWN`
   moves to 2.1; `POLARS_FLOOR` is unchanged.
2. **Version profiles.** `compat/profile.py` defines `PolarsProfile`
   (`POLARS_1_X`, `POLARS_2_X`) and `PanderaProfile` (`PANDERA_PRE_0_36`,
   `PANDERA_0_36`). Every divergence is a named boolean field
   (`signed_uint64_supertype_int128`, `strict_is_in`, …) so call sites read
   as the behavior they branch on, not as version arithmetic. The polars
   dtype-constructor signature table is keyed by major directly.
3. **Selection.** The detected version (ADR-0001's detection chain — CLI
   flag, `[tool.polypolarism]`, lockfile, installed environment, dependency
   floor) now feeds analysis: the CLI wraps the run in `use_profiles(...)`,
   a `ContextVar`, so no signature in the analyzer changed. Library callers
   that never select a profile get the **newest** behavior
   (`POLARS_2_X` / `PANDERA_0_36`), as does `--no-version-check` (which
   skips detection; explicit `--polars-version` / `--pandera-version` still
   apply).
4. **`pple-removed-api`** (new error code): methods / keyword arguments /
   `how=` values removed in polars 2.0, under the 2.x profile only. Every
   table entry was probed to work on 1.44.2 and raise on 2.1.0; entries that
   already failed on 1.44 were dropped. Under 1.x the calls stay
   un-flagged — no deprecation warnings (ADR-0001's rationale still holds).
5. **Tests pin profiles, not environments.**
   - Golden fixtures directly under `tests/fixtures/{valid,invalid,warning}`
     run under the default (newest) profiles; version-specific twins live in
     profile directories (`tests/fixtures/polars1/`,
     `polars1_pandera_pre036/`) mapped in `test_fixtures.PROFILE_DIRS`.
   - Unit tests of 1.x-only behavior carry `@pytest.mark.polars1` /
     `@pytest.mark.pandera_pre036` (applied by an autouse fixture in
     `tests/conftest.py`); `tests/test_polars_profiles.py` pins every
     divergent cell under both profiles.
   - The runtime differential harness no longer reads verdicts from the
     goldens: it recomputes them with `check_file` under the profiles of the
     **installed** polars / pandera, so one corpus cross-checks either
     major. CI runs it twice (locked 1.x, and polars 2.x + pandera ≥ 0.36).
6. **Patito**: 0.8.6 (latest) is incompatible with polars 2 in
   `Model.examples()` (JakobGM/patito#168, open). Validation works, so only
   the harness's input synthesis changed — it builds frames from
   `Model.example()` instead, on both majors.

Minor releases inside a major can still move a cell (polars 2.2.0 fixed the
UInt128 grouped-`product` panic that 2.1.0 still had). Profiles stay
per-major and follow the newest release of that major: a cell fixed in a
later minor is modeled as fixed (no false positive on current polars,
ADR-0009), at the cost of silence for the older minors.

## Consequences

- Correct verdicts for both majors from one installation; the version a
  project actually runs decides.
- The default profile is a policy choice: an undetectable environment is
  analyzed as 2.x. Projects pinned to 1.x through a lockfile, an installed
  polars, or `[tool.polypolarism]` are unaffected.
- Every future divergence costs a profile field, a `test_polars_profiles`
  case under both profiles, and (usually) a fixture twin pair. The
  "fields only on evidence" rule of ADR-0001 still applies — every field
  here is backed by a probe.
- A polars 3.0 would currently be analyzed with the 2.x profile; the next
  major needs the same review (`POLARS_LATEST_KNOWN` must not cross it
  automatically).

## Not covered (known gaps)

Silent today on both profiles — no false positives, possible false
negatives on 2.x:

- `pl.Categorical(ordering=...)` (TypeError on 2.x) — dtype constructor calls
  are not routed through the removed-API check.
- `list.gather` / `str.contains_any` / `str.replace_many` with a flat
  argument (2.x InvalidOperationError) — these methods are unmodeled.
- `Expr.shift(None)` raising on 2.x.
- `pl.datetime` / `pl.repeat` output naming and `list.to_struct` outer-null
  preservation — the functions are unmodeled.
- Grouped-context `cum_sum` on Decimal (precision 38 on 2.x).
- polars 1.x horizontal concat padding (pre-existing leniency; 2.x no longer
  pads, which the model already matches).
