"""Independent sales metric calculations."""

import pandas as pd


def calculate_total_revenue(sales: pd.DataFrame) -> float:
    """Return the sum of the sales revenue column."""
    if sales.empty:
        return 0.0
    return float(sales["receita"].sum())


def count_orders(sales: pd.DataFrame) -> int:
    """Return the number of distinct order identifiers."""
    if sales.empty:
        return 0
    return int(sales["pedido_id"].nunique())


def _count_orders_with_status(sales: pd.DataFrame, status: str) -> int:
    return int(sales.loc[sales["status"].eq(status), "pedido_id"].nunique())


def calculate_average_ticket(sales: pd.DataFrame) -> float:
    """Return total revenue divided by distinct completed orders."""
    if sales.empty:
        return 0.0

    completed_orders = _count_orders_with_status(sales, "concluido")
    if completed_orders == 0:
        return 0.0
    return calculate_total_revenue(sales) / completed_orders


def count_unique_customers(sales: pd.DataFrame) -> int:
    """Return the number of distinct customer identifiers."""
    if sales.empty:
        return 0
    return int(sales["cliente_id"].nunique())


def calculate_average_revenue_per_customer(sales: pd.DataFrame) -> float:
    """Return completed-order revenue per distinct customer with completed sales."""
    if sales.empty:
        return 0.0

    completed_sales = sales.loc[sales["status"].eq("concluido")]
    completed_customers = completed_sales["cliente_id"].nunique()
    if completed_customers == 0:
        return 0.0
    return float(completed_sales["receita"].sum() / completed_customers)


def calculate_cancellation_rate(sales: pd.DataFrame) -> float:
    """Return the percentage of distinct orders marked as cancelled."""
    if sales.empty:
        return 0.0

    total_orders = count_orders(sales)
    if total_orders == 0:
        return 0.0

    cancelled_orders = _count_orders_with_status(sales, "cancelado")
    return cancelled_orders / total_orders * 100
