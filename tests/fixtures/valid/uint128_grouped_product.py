"""Grouped ``product`` on UInt128 is valid on polars 2.x (2.2.0+).

polars 1.x through 2.1.0 panicked in rust on this cell (see
``polars1/invalid/uint128_grouped_product_panic``); 2.2.0 fixed it and keeps
the UInt128 width in ``group_by().agg()`` and ``over`` alike. The 2.x profile
follows current polars (ADR-0009: no false positive), at the cost of
silence for 2.0/2.1.
"""

import pandera.polars as pa
import polars as pl
from pandera.typing.polars import DataFrame


class Readings(pa.DataFrameModel):
    device: str
    big_u: pl.UInt128


class DeviceProduct(pa.DataFrameModel):
    device: str
    prod: pl.UInt128


class WindowProduct(pa.DataFrameModel):
    prod: pl.UInt128


def agg_product_uint128(df: DataFrame[Readings]) -> DataFrame[DeviceProduct]:
    return df.group_by("device").agg(pl.col("big_u").product().alias("prod"))


def over_product_uint128(df: DataFrame[Readings]) -> DataFrame[WindowProduct]:
    return df.select(pl.col("big_u").product().over("device").alias("prod"))
