"""Valid (polars 1.x) contrast for issue #54: ``cat.get_categories()``.

Probed on polars 1.41.2: ``cat.get_categories()`` -> String (length-changing,
no nulls even for a nullable receiver). The method was removed in polars 2.0
— see ``tests/fixtures/invalid/removed_api.py``.
"""

import pandera.polars as pa
import polars as pl
from pandera.typing.polars import DataFrame


class In(pa.DataFrameModel):
    color: pl.Categorical
    size: pl.Enum


class Cats(pa.DataFrameModel):
    color: str


def color_categories(df: DataFrame[In]) -> DataFrame[Cats]:
    return df.select(pl.col("color").cat.get_categories())
