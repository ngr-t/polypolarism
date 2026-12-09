"""Invalid (polars 1.x): operations polars 2.0 started accepting.

Probed (polars 1.44.2): Decimal ``//`` / ``%`` and ``cum_max`` on a String
column raise InvalidOperationError. polars 2.x accepts them — see
``tests/fixtures/valid/decimal_floordiv_cum_strings.py``.
"""

import pandera.polars as pa
import polars as pl
from pandera.typing.polars import DataFrame


class In(pa.DataFrameModel):
    flag: bool
    n: pl.Int64
    label: str
    amount: pl.Decimal(10, 2)


class DecOut(pa.DataFrameModel):
    q: pl.Decimal(38, 2)
    r: pl.Decimal(38, 2)

    class Config:
        strict = True


def decimal_floordiv_mod(df: DataFrame[In]) -> DataFrame[DecOut]:
    return df.select(q=pl.col("amount") // 2, r=pl.col("amount") % pl.col("n"))


class Running(pa.DataFrameModel):
    label: str

    class Config:
        strict = True


def running_max_label(df: DataFrame[In]) -> DataFrame[Running]:
    return df.select(pl.col("label").cum_max())
