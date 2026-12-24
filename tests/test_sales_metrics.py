import pandas as pd
import pytest

from src.metrics.sales_metrics import (
    calculate_average_ticket,
    calculate_average_revenue_per_customer,
    calculate_cancellation_rate,
    calculate_total_revenue,
    count_orders,
    count_unique_customers,
)


@pytest.fixture
def sales_data() -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "pedido_id": "PED-1",
                "cliente_id": "CLI-1",
                "status": "concluido",
                "receita": 120.0,
            },
            {
                "pedido_id": "PED-2",
                "cliente_id": "CLI-1",
                "status": "concluido",
                "receita": 80.0,
            },
            {
                "pedido_id": "PED-3",
                "cliente_id": "CLI-2",
                "status": "cancelado",
                "receita": 0.0,
            },
            {
                "pedido_id": "PED-4",
                "cliente_id": "CLI-3",
                "status": "cancelado",
                "receita": 0.0,
            },
        ]
    )


def test_calculates_all_sales_metrics(sales_data):
    assert calculate_total_revenue(sales_data) == pytest.approx(200.0)
    assert count_orders(sales_data) == 4
    assert calculate_average_ticket(sales_data) == pytest.approx(100.0)
    assert count_unique_customers(sales_data) == 3
    assert calculate_cancellation_rate(sales_data) == pytest.approx(50.0)
    assert calculate_average_revenue_per_customer(sales_data) == pytest.approx(200.0)


def test_empty_dataframe_returns_zero_for_all_metrics():
    sales = pd.DataFrame()

    assert calculate_total_revenue(sales) == 0
    assert count_orders(sales) == 0
    assert calculate_average_ticket(sales) == 0
    assert count_unique_customers(sales) == 0
    assert calculate_cancellation_rate(sales) == 0
    assert calculate_average_revenue_per_customer(sales) == 0.0


def test_average_revenue_per_customer_counts_distinct_completed_customers(
    sales_data,
):
    sales_data.loc[1, "cliente_id"] = "CLI-4"

    assert calculate_average_revenue_per_customer(sales_data) == pytest.approx(100.0)


def test_average_revenue_per_customer_excludes_cancelled_only_customers(sales_data):
    assert calculate_average_revenue_per_customer(sales_data) == pytest.approx(200.0)


def test_average_revenue_per_customer_is_zero_without_completed_orders(sales_data):
    cancelled_sales = sales_data.loc[sales_data["status"] == "cancelado"]

    assert calculate_average_revenue_per_customer(cancelled_sales) == 0.0


def test_average_ticket_is_zero_without_completed_orders():
    sales = pd.DataFrame(
        [
            {
                "pedido_id": "PED-1",
                "cliente_id": "CLI-1",
                "status": "cancelado",
                "receita": 0.0,
            }
        ]
    )

    assert calculate_average_ticket(sales) == 0


def test_all_cancelled_orders_have_a_full_cancellation_rate():
    sales = pd.DataFrame(
        [
            {
                "pedido_id": "PED-1",
                "cliente_id": "CLI-1",
                "status": "cancelado",
                "receita": 0.0,
            },
            {
                "pedido_id": "PED-2",
                "cliente_id": "CLI-1",
                "status": "cancelado",
                "receita": 0.0,
            },
        ]
    )

    assert calculate_total_revenue(sales) == 0
    assert calculate_average_ticket(sales) == 0
    assert calculate_cancellation_rate(sales) == 100


def test_repeated_customers_are_counted_once(sales_data):
    assert count_unique_customers(sales_data) == 3


def test_repeated_order_identifiers_are_counted_once():
    sales = pd.DataFrame(
        [
            {
                "pedido_id": "PED-1",
                "cliente_id": "CLI-1",
                "status": "concluido",
                "receita": 100.0,
            },
            {
                "pedido_id": "PED-2",
                "cliente_id": "CLI-2",
                "status": "cancelado",
                "receita": 0.0,
            },
            {
                "pedido_id": "PED-2",
                "cliente_id": "CLI-2",
                "status": "cancelado",
                "receita": 0.0,
            },
        ]
    )

    assert count_orders(sales) == 2
    assert calculate_cancellation_rate(sales) == pytest.approx(50.0)
