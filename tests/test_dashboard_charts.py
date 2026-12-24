import pandas as pd
import plotly.graph_objects as go

from src.dashboard.charts import (
    aggregate_monthly_revenue,
    build_monthly_revenue_chart,
)


def _sales_data() -> pd.DataFrame:
    return pd.DataFrame(
        [
            {"data": "2025-03-02", "receita": 30.0},
            {"data": "2025-01-10", "receita": 10.0},
            {"data": "2025-02-15", "receita": 20.0},
            {"data": "2025-01-25", "receita": 15.0},
        ]
    ).assign(data=lambda sales: pd.to_datetime(sales["data"]))


def test_aggregates_revenue_for_each_month():
    monthly = aggregate_monthly_revenue(_sales_data())

    assert monthly["receita"].tolist() == [25.0, 20.0, 30.0]


def test_returns_months_in_chronological_order():
    monthly = aggregate_monthly_revenue(_sales_data())

    assert monthly["mes"].tolist() == [
        pd.Timestamp("2025-01-01"),
        pd.Timestamp("2025-02-01"),
        pd.Timestamp("2025-03-01"),
    ]


def test_builds_plotly_monthly_revenue_chart():
    chart = build_monthly_revenue_chart(_sales_data())

    assert isinstance(chart, go.Figure)
    assert chart.to_plotly_json()["data"][0]["type"] == "bar"
    assert chart.layout.title.text == "Receita por mês"


def test_builds_empty_chart_for_empty_sales():
    chart = build_monthly_revenue_chart(
        pd.DataFrame(
            {
                "data": pd.Series(dtype="datetime64[ns]"),
                "receita": pd.Series(dtype="float64"),
            }
        )
    )

    assert isinstance(chart, go.Figure)
    assert list(chart.to_plotly_json()["data"][0]["x"]) == []
