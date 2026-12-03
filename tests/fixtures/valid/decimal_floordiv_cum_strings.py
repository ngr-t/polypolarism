"""Valid (polars 2.x): operations polars 2.0 started accepting.

Probed (polars 2.1.0): Decimal ``//`` and ``%`` yield ``Decimal(38, scale)``
(integer partners and Decimal partners alike), and ``cum_max`` / ``cum_min``
accept String (and Binary) receivers, keeping the dtype. polars 1.x raised
InvalidOperationError on all of them — see
``tests/fixtures/polars1/invalid/decimal_floordiv_cum_strings.py``.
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
