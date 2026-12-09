"""Invalid (polars 2.x): Boolean x integer logic and String + Decimal.

Probed (polars 2.1.0): ``&`` / ``|`` / ``^`` between a Boolean and an
integer raise ComputeError, and ``String + Decimal`` raises
InvalidOperationError. polars 1.x computed them (integer bitwise result /
string concatenation) — see
``tests/fixtures/polars1/valid/bool_int_logic_and_string_decimal.py``.
"""

import pandera.polars as pa
import polars as pl
from pandera.typing.polars import DataFrame


class In(pa.DataFrameModel):
    flag: bool
    n: pl.Int64
    label: str
    amount: pl.Decimal(10, 2)


def flag_and_int(df: DataFrame[In]):
    return df.select(x=pl.col("flag") & pl.col("n"))


def label_plus_amount(df: DataFrame[In]):
    return df.select(x=pl.col("label") + pl.col("amount"))
