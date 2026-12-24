"""Plotly chart builders for sales dashboard data."""

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go


def aggregate_monthly_revenue(sales: pd.DataFrame) -> pd.DataFrame:
    """Group revenue by calendar month and return months chronologically."""
    if sales.empty:
        return pd.DataFrame(
            {
                "mes": pd.Series(dtype="datetime64[ns]"),
                "receita": pd.Series(dtype="float64"),
            }
        )

    monthly_sales = sales.assign(
        mes=sales["data"].dt.to_period("M").dt.to_timestamp()
    )
    monthly_revenue = monthly_sales.groupby("mes", as_index=False).agg(
        receita=("receita", "sum")
    )
    return monthly_revenue.sort_values(by="mes", ignore_index=True)


def build_monthly_revenue_chart(sales: pd.DataFrame) -> go.Figure:
    """Build a monthly revenue bar chart from the supplied sales rows."""
    monthly_revenue = aggregate_monthly_revenue(sales)
    figure = px.bar(
        monthly_revenue,
        x="mes",
        y="receita",
        labels={"mes": "Mês", "receita": "Receita (R$)"},
        title="Receita por mês",
    )
    figure.update_traces(
        marker_color="#0f766e",
        hovertemplate=(
            "<b>%{x|%b/%Y}</b><br>Receita: R$ %{y:,.2f}<extra></extra>"
        ),
    )
    figure.update_layout(template="plotly_white", height=420)
    figure.update_xaxes(tickformat="%b %Y", dtick="M1", title=None)
    figure.update_yaxes(tickprefix="R$ ", tickformat=",.2f", title=None)
    return figure
