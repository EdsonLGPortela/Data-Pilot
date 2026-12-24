"""Streamlit entry point for the DataPilot sales dashboard."""

import streamlit as st

from src.agent.assistant import AssistantError, run_sales_assistant
from src.agent.openrouter_client import OpenRouterError
from src.dashboard.charts import build_monthly_revenue_chart
from src.dashboard.filters import filter_sales_by_category
from src.data.data_loader import load_sales_data
from src.metrics.sales_metrics import (
    calculate_average_ticket,
    calculate_average_revenue_per_customer,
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

    metric_columns = st.columns(3)
    metric_columns[0].metric(
        "Receita total", _format_brl(calculate_total_revenue(filtered_sales))
    )
    metric_columns[1].metric(
        "Quantidade de pedidos", _format_integer(count_orders(filtered_sales))
    )
    metric_columns[2].metric(
        "Ticket médio", _format_brl(calculate_average_ticket(filtered_sales))
    )
    metric_columns = st.columns(3)
    metric_columns[0].metric(
        "Clientes únicos", _format_integer(count_unique_customers(filtered_sales))
    )
    metric_columns[1].metric(
        "Taxa de cancelamento",
        f"{calculate_cancellation_rate(filtered_sales):.1f}%",
    )
    metric_columns[2].metric(
        "Receita média por cliente",
        _format_brl(calculate_average_revenue_per_customer(filtered_sales)),
    )

    st.plotly_chart(
        build_monthly_revenue_chart(filtered_sales),
        width="stretch",
    )


def _render_conversation_page() -> None:
    st.title("DataPilot")
    st.subheader("Converse com os dados")
    if "data_pilot_chat_history" not in st.session_state:
        st.session_state["data_pilot_chat_history"] = []

    history = st.session_state["data_pilot_chat_history"]
    for message in history:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])

    question = st.chat_input("Pergunte sobre os indicadores de vendas")
    if not question:
        return

    with st.chat_message("user"):
        st.markdown(question)

    try:
        sales = load_sales_data()
        answer = run_sales_assistant(
            question,
            sales,
            conversation_history=history.copy(),
        )
    except (OpenRouterError, AssistantError, ValueError, OSError):
        with st.chat_message("assistant"):
            st.error(
                "Não foi possível responder agora. Verifique a configuração "
                "e os dados e tente novamente."
            )
        return

    history.extend(
        [
            {"role": "user", "content": question},
            {"role": "assistant", "content": answer},
        ]
    )
    with st.chat_message("assistant"):
        st.markdown(answer)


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
