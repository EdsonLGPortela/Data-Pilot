"""Data filtering helpers for dashboard views."""

from collections.abc import Sequence

import pandas as pd


def filter_sales_by_category(
    sales: pd.DataFrame, categories: Sequence[str] | None
) -> pd.DataFrame:
    """Return a copy of sales restricted to selected categories.

    Passing ``None`` returns a copy containing all categories.
    """
    if categories is None:
        return sales.copy()
    return sales.loc[sales["categoria"].isin(categories)].copy()
