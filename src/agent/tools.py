"""Allowlisted metric tools exposed to the sales assistant."""

import json
from collections.abc import Callable

import pandas as pd
from openai.types.chat import ChatCompletionFunctionToolParam

from src.metrics.sales_metrics import (
    calculate_average_ticket,
    calculate_average_revenue_per_customer,
    calculate_cancellation_rate,
    calculate_total_revenue,
    count_orders,
    count_unique_customers,
)

TOOL_DEFINITIONS: list[ChatCompletionFunctionToolParam] = [
    {
        "type": "function",
        "function": {
            "name": "calculate_total_revenue",
            "description": "Use para consultar a receita total dos pedidos.",
            "parameters": {
                "type": "object",
                "properties": {},
                "required": [],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "count_orders",
            "description": "Use para consultar a quantidade de pedidos distintos, incluindo cancelados.",
            "parameters": {
                "type": "object",
                "properties": {},
                "required": [],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "calculate_average_ticket",
            "description": "Use para consultar o ticket médio dos pedidos concluídos.",
            "parameters": {
                "type": "object",
                "properties": {},
                "required": [],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "calculate_average_revenue_per_customer",
            "description": "Use para consultar a receita média por cliente com pedidos concluídos.",
            "parameters": {
                "type": "object",
                "properties": {},
                "required": [],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "count_unique_customers",
            "description": "Use para consultar a quantidade de clientes distintos.",
            "parameters": {
                "type": "object",
                "properties": {},
                "required": [],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "calculate_cancellation_rate",
            "description": "Use para consultar a porcentagem de pedidos cancelados.",
            "parameters": {
                "type": "object",
                "properties": {},
                "required": [],
                "additionalProperties": False,
            },
        },
    },
]

TOOL_FUNCTIONS: dict[str, Callable[[pd.DataFrame], int | float]] = {
    "calculate_total_revenue": calculate_total_revenue,
    "count_orders": count_orders,
    "calculate_average_ticket": calculate_average_ticket,
    "calculate_average_revenue_per_customer": calculate_average_revenue_per_customer,
    "count_unique_customers": count_unique_customers,
    "calculate_cancellation_rate": calculate_cancellation_rate,
}


class ToolDispatchError(ValueError):
    """Base exception for invalid or failed metric tool dispatch."""


class UnknownToolError(ToolDispatchError):
    """Raised when a requested tool is not in the allowlist."""


class InvalidToolArgumentsError(ToolDispatchError):
    """Raised when tool arguments do not match the empty schema."""


class InvalidToolResultError(ToolDispatchError):
    """Raised when a metric does not return a finite JSON number."""


def execute_tool(
    name: str, arguments: str, sales: pd.DataFrame
) -> str:
    """Validate and execute an allowlisted metric, returning JSON numeric data."""
    if name not in TOOL_FUNCTIONS:
        raise UnknownToolError(f"Ferramenta desconhecida: {name!r}.")
    if not isinstance(arguments, str):
        raise InvalidToolArgumentsError("Os argumentos devem ser um objeto JSON vazio.")

    try:
        parsed_arguments = json.loads(arguments)
    except json.JSONDecodeError:
        raise InvalidToolArgumentsError("Os argumentos não contêm JSON válido.") from None

    if not isinstance(parsed_arguments, dict) or parsed_arguments:
        raise InvalidToolArgumentsError(
            "A ferramenta não aceita argumentos; envie um objeto JSON vazio."
        )

    result = TOOL_FUNCTIONS[name](sales)
    if isinstance(result, bool) or not isinstance(result, (int, float)):
        raise InvalidToolResultError("A ferramenta não retornou um número válido.")

    try:
        return json.dumps(result, allow_nan=False)
    except (TypeError, ValueError, OverflowError):
        raise InvalidToolResultError(
            "A ferramenta não retornou um número JSON válido."
        ) from None
