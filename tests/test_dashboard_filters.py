import pandas as pd

from src.dashboard.filters import filter_sales_by_category


def test_filter_returns_only_selected_categories():
    sales = pd.DataFrame(
        {
            "categoria": ["Acessórios", "Eletrônicos", "Acessórios"],
            "receita": [10.0, 20.0, 30.0],
        }
    )
    original = sales.copy(deep=True)

    filtered = filter_sales_by_category(sales, ["Acessórios"])

    assert filtered["categoria"].tolist() == ["Acessórios", "Acessórios"]
    assert sales.equals(original)
    assert filtered is not sales


def test_none_returns_all_categories_without_mutating_input():
    sales = pd.DataFrame(
        {
            "categoria": ["Acessórios", "Eletrônicos"],
            "receita": [10.0, 20.0],
        }
    )

    filtered = filter_sales_by_category(sales, None)

    assert filtered.equals(sales)
    assert filtered is not sales
