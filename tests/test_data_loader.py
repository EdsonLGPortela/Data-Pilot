import pandas as pd
import pytest

from src.data.data_loader import (
    clean_sales_data,
    load_sales_data,
    process_sales_data,
)


@pytest.fixture
def sales_data() -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "pedido_id": "PED-1",
                "data": "2025-01-10",
                "produto": "Produto A",
                "categoria": "Categoria",
                "cliente_id": "CLI-1",
                "cidade": "São Paulo",
                "canal": "site",
                "quantidade": "2",
                "preco_unitario": "10.50",
                "status": "  CoNcLuIdO ",
            },
            {
                "pedido_id": "PED-2",
                "data": "2025-01-11",
                "produto": "Produto B",
                "categoria": "Categoria",
                "cliente_id": "CLI-2",
                "cidade": "Recife",
                "canal": "loja",
                "quantidade": "3",
                "preco_unitario": "5",
                "status": " CANCELADO ",
            },
        ]
    )


def test_loads_csv_and_converts_dates(tmp_path, sales_data):
    csv_path = tmp_path / "sales.csv"
    sales_data.to_csv(csv_path, index=False)

    loaded = load_sales_data(csv_path)

    assert len(loaded) == 2
    assert pd.api.types.is_datetime64_any_dtype(loaded["data"])
    assert loaded.loc[0, "data"] == pd.Timestamp("2025-01-10")


def test_normalizes_status_and_calculates_revenue(sales_data):
    cleaned = clean_sales_data(sales_data)

    assert cleaned["status"].tolist() == ["concluido", "cancelado"]
    assert cleaned["receita"].tolist() == [21.0, 0.0]


def test_rejects_overflow_in_calculated_revenue(sales_data):
    sales_data.loc[0, "quantidade"] = "1e308"
    sales_data.loc[0, "preco_unitario"] = "2"

    with pytest.raises(ValueError, match="Receitas não finitas") as error:
        clean_sales_data(sales_data)

    assert "linhas do CSV: 2" in str(error.value)


def test_accepts_both_valid_statuses(sales_data):
    cleaned = clean_sales_data(sales_data)

    assert set(cleaned["status"]) == {"concluido", "cancelado"}


def test_rejects_unknown_status_and_reports_csv_line(tmp_path, sales_data):
    sales_data.loc[1, "status"] = "pendente"
    csv_path = tmp_path / "sales.csv"
    sales_data.to_csv(csv_path, index=False)

    with pytest.raises(ValueError) as error:
        load_sales_data(csv_path)

    assert "pendente" in str(error.value)
    assert "Linhas do CSV: 3" in str(error.value)


def test_removes_only_exact_duplicate_rows(sales_data):
    duplicated = pd.concat([sales_data, sales_data.iloc[[0]]], ignore_index=True)

    cleaned = clean_sales_data(duplicated)

    assert len(cleaned) == 2
    assert cleaned["pedido_id"].is_unique


def test_rejects_conflicting_rows_with_same_order_id(sales_data):
    conflicting = sales_data.copy()
    conflicting.loc[1, "pedido_id"] = "PED-1"

    with pytest.raises(ValueError, match="PED-1"):
        clean_sales_data(conflicting)


def test_rejects_missing_required_columns(sales_data):
    incomplete = sales_data.drop(columns="cliente_id")

    with pytest.raises(ValueError, match="cliente_id"):
        clean_sales_data(incomplete)


def test_reports_missing_input_file(tmp_path):
    with pytest.raises(FileNotFoundError, match="Arquivo de vendas não encontrado"):
        load_sales_data(tmp_path / "missing.csv")


@pytest.mark.parametrize(
    ("column", "value", "message"),
    [
        ("data", "data-invalida", "Datas inválidas"),
        ("quantidade", "duas", "Valores numéricos inválidos"),
        ("preco_unitario", "-1", "não pode conter valores negativos"),
    ],
)
def test_rejects_invalid_values(sales_data, column, value, message):
    invalid = sales_data.copy()
    invalid.loc[0, column] = value

    with pytest.raises(ValueError, match=message):
        clean_sales_data(invalid)


def test_process_saves_cleaned_csv(tmp_path, sales_data):
    input_path = tmp_path / "sales.csv"
    output_path = tmp_path / "processed" / "sales_clean.csv"
    sales_data.to_csv(input_path, index=False)

    processed = process_sales_data(input_path, output_path)

    assert output_path.exists()
    saved = pd.read_csv(output_path)
    assert saved["receita"].tolist() == processed["receita"].tolist()
    assert "Unnamed: 0" not in saved.columns
