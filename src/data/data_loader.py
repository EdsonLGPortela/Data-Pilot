"""Load, validate, clean, and persist sales data."""

from __future__ import annotations

import math
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
RAW_SALES_PATH = PROJECT_ROOT / "data" / "raw" / "sales.csv"
PROCESSED_SALES_PATH = PROJECT_ROOT / "data" / "processed" / "sales_clean.csv"

REQUIRED_COLUMNS = (
    "pedido_id",
    "data",
    "produto",
    "categoria",
    "cliente_id",
    "cidade",
    "canal",
    "quantidade",
    "preco_unitario",
    "status",
)


def validate_required_columns(data: pd.DataFrame) -> None:
    """Raise a clear error when required sales fields are absent."""
    missing = [column for column in REQUIRED_COLUMNS if column not in data.columns]
    if missing:
        raise ValueError(
            "Colunas obrigatórias ausentes no CSV: " + ", ".join(missing)
        )


def _invalid_rows(mask: pd.Series) -> str:
    """Format source CSV line numbers for invalid values."""
    return ", ".join(str(index + 2) for index in mask[mask].index[:10])


def _validate_required_values(data: pd.DataFrame) -> None:
    for column in REQUIRED_COLUMNS:
        missing = data[column].isna()
        if pd.api.types.is_object_dtype(data[column]) or pd.api.types.is_string_dtype(
            data[column]
        ):
            missing = missing | data[column].astype("string").str.strip().eq("")
        if missing.any():
            raise ValueError(
                f"Valores ausentes ou vazios na coluna '{column}', "
                f"linhas do CSV: {_invalid_rows(missing)}."
            )


def _convert_date(data: pd.DataFrame) -> None:
    converted = pd.to_datetime(data["data"], errors="coerce", format="mixed")
    invalid = converted.isna()
    if invalid.any():
        raise ValueError(
            "Datas inválidas na coluna 'data', "
            f"linhas do CSV: {_invalid_rows(invalid)}."
        )
    data["data"] = converted


def _convert_numeric(data: pd.DataFrame) -> None:
    for column in ("quantidade", "preco_unitario"):
        converted = pd.to_numeric(data[column], errors="coerce")
        invalid = converted.isna() | ~converted.map(math.isfinite)
        if invalid.any():
            raise ValueError(
                f"Valores numéricos inválidos na coluna '{column}', "
                f"linhas do CSV: {_invalid_rows(invalid)}."
            )
        data[column] = converted

    invalid_quantity = (data["quantidade"] <= 0) | (
        data["quantidade"] % 1 != 0
    )
    if invalid_quantity.any():
        raise ValueError(
            "A coluna 'quantidade' deve conter inteiros positivos, "
            f"linhas do CSV: {_invalid_rows(invalid_quantity)}."
        )

    invalid_price = data["preco_unitario"] < 0
    if invalid_price.any():
        raise ValueError(
            "A coluna 'preco_unitario' não pode conter valores negativos, "
            f"linhas do CSV: {_invalid_rows(invalid_price)}."
        )


def clean_sales_data(data: pd.DataFrame) -> pd.DataFrame:
    """Validate and clean a sales DataFrame without modifying its input."""
    validate_required_columns(data)
    cleaned = data.copy().reset_index(drop=True)
    _validate_required_values(cleaned)
    _convert_date(cleaned)
    _convert_numeric(cleaned)
    cleaned["status"] = (
        cleaned["status"]
        .astype("string")
        .str.strip()
        .str.lower()
        .str.replace(r"\s+", " ", regex=True)
    )
    invalid_status = ~cleaned["status"].isin({"concluido", "cancelado"})
    if invalid_status.any():
        unknown_statuses = ", ".join(
            repr(status)
            for status in cleaned.loc[invalid_status, "status"].drop_duplicates()
        )
        raise ValueError(
            f"Status desconhecido na coluna 'status': {unknown_statuses}. "
            f"Linhas do CSV: {_invalid_rows(invalid_status)}."
        )

    cleaned = cleaned.drop_duplicates(keep="first").reset_index(drop=True)
    conflicting_ids = cleaned.loc[
        cleaned.duplicated(subset="pedido_id", keep=False), "pedido_id"
    ].drop_duplicates()
    if not conflicting_ids.empty:
        examples = ", ".join(str(order_id) for order_id in conflicting_ids.head(10))
        raise ValueError(
            "Pedidos com identificador repetido e dados conflitantes: "
            f"{examples}."
        )

    completed = cleaned["status"].eq("concluido")
    completed_revenue = (
        cleaned.loc[completed, "quantidade"]
        * cleaned.loc[completed, "preco_unitario"]
    )
    invalid_revenue = ~completed_revenue.map(math.isfinite)
    if invalid_revenue.any():
        raise ValueError(
            "Receitas não finitas após multiplicar quantidade por preço "
            f"unitário, linhas do CSV: {_invalid_rows(invalid_revenue)}."
        )

    cleaned["receita"] = 0.0
    cleaned.loc[completed_revenue.index, "receita"] = completed_revenue
    return cleaned


def load_sales_data(path: str | Path = RAW_SALES_PATH) -> pd.DataFrame:
    """Read a sales CSV and return its validated, cleaned contents."""
    source = Path(path)
    try:
        data = pd.read_csv(source, encoding="utf-8-sig")
    except FileNotFoundError as error:
        raise FileNotFoundError(f"Arquivo de vendas não encontrado: {source}") from error
    except pd.errors.EmptyDataError as error:
        raise ValueError(f"Arquivo de vendas vazio ou sem cabeçalho: {source}") from error
    except (pd.errors.ParserError, UnicodeDecodeError) as error:
        raise ValueError(f"Não foi possível ler o CSV de vendas '{source}': {error}") from error
    except OSError as error:
        raise OSError(f"Não foi possível acessar o CSV de vendas '{source}': {error}") from error

    return clean_sales_data(data)


def save_sales_data(
    data: pd.DataFrame, path: str | Path = PROCESSED_SALES_PATH
) -> None:
    """Save cleaned sales data as UTF-8 CSV without a DataFrame index."""
    destination = Path(path)
    try:
        destination.parent.mkdir(parents=True, exist_ok=True)
        data.to_csv(destination, index=False, encoding="utf-8")
    except OSError as error:
        raise OSError(
            f"Não foi possível salvar os dados tratados em '{destination}': {error}"
        ) from error


def process_sales_data(
    input_path: str | Path = RAW_SALES_PATH,
    output_path: str | Path = PROCESSED_SALES_PATH,
) -> pd.DataFrame:
    """Load, clean, save, and return sales data."""
    cleaned = load_sales_data(input_path)
    save_sales_data(cleaned, output_path)
    return cleaned
