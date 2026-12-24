"""Streamlit entry point for the DataPilot sales dashboard."""

import streamlit as st

from src.dashboard.charts import build_monthly_revenue_chart
from src.dashboard.filters import filter_sales_by_category
from src.data.data_loader import load_sales_data
from src.metrics.sales_metrics import (
    calculate_average_ticket,
    calculate_cancellation_rate,
    calculate_total_revenue,
    count_orders,
    count_unique_customers,
)


def _format_brl(value: float) -> str:
    integer, decimal = f"{value:,.2f}".split(".")
    return f"R$ {integer.replace(',', '.')},{decimal}"


def _format_integer(value: int) -> str:
    return f"{value:,}".replace(",", ".")


def _render_dashboard() -> None:
    sales = load_sales_data()
    categories = sorted(sales["categoria"].unique().tolist())
    selected_categories = st.sidebar.multiselect(
        "Categorias",
        options=categories,
        default=categories,
    )
    filtered_sales = filter_sales_by_category(sales, selected_categories)

    st.title("DataPilot")
    st.write(
        "Acompanhe os principais indicadores e a evolução mensal da receita."
    )

    metric_columns = st.columns(5)
    metric_columns[0].metric(
        "Receita total", _format_brl(calculate_total_revenue(filtered_sales))
    )
    metric_columns[1].metric(
        "Quantidade de pedidos", _format_integer(count_orders(filtered_sales))
    )
    metric_columns[2].metric(
        "Ticket médio", _format_brl(calculate_average_ticket(filtered_sales))
    )
    metric_columns[3].metric(
        "Clientes únicos", _format_integer(count_unique_customers(filtered_sales))
    )
    metric_columns[4].metric(
        "Taxa de cancelamento",
        f"{calculate_cancellation_rate(filtered_sales):.1f}%",
    )

    st.plotly_chart(
        build_monthly_revenue_chart(filtered_sales),
        width="stretch",
    )


def _render_conversation_page() -> None:
    st.title("DataPilot")
    st.subheader("Converse com os dados")
    st.info(
        "A funcionalidade de conversação com os dados será implementada "
        "nas próximas etapas."
    )


def main() -> None:
    st.set_page_config(page_title="DataPilot", layout="wide")
    page = st.sidebar.radio(
        "Navegação",
        options=("Painel", "Converse com os dados"),
    )
    if page == "Painel":
        _render_dashboard()
    else:
        _render_conversation_page()


if __name__ == "__main__":
    main()
