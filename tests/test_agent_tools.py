import json
from unittest.mock import Mock

import pandas as pd
import pytest

from src.agent.tools import (
    TOOL_DEFINITIONS,
    TOOL_FUNCTIONS,
    InvalidToolArgumentsError,
    UnknownToolError,
    execute_tool,
)


@pytest.fixture
def sales_data() -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "pedido_id": "PED-1",
                "cliente_id": "CLI-1",
                "status": "concluido",
                "receita": 120.25,
            },
            {
                "pedido_id": "PED-2",
                "cliente_id": "CLI-1",
                "status": "concluido",
                "receita": 50.25,
            },
            {
                "pedido_id": "PED-3",
                "cliente_id": "CLI-2",
                "status": "cancelado",
                "receita": 0.0,
            },
        ]
    )


def test_defines_six_tools_with_empty_argument_schemas():
    function_schemas = [tool["function"] for tool in TOOL_DEFINITIONS]

    assert {schema["name"] for schema in function_schemas} == set(TOOL_FUNCTIONS)
    assert len(function_schemas) == 6
    for schema in function_schemas:
        assert schema.get("description")
        parameters = schema.get("parameters")
        assert isinstance(parameters, dict)
        assert parameters.get("properties") == {}
        assert parameters.get("required") == []


@pytest.mark.parametrize(
    ("name", "expected"),
    [
        ("calculate_total_revenue", 170.5),
        ("count_orders", 3),
        ("calculate_average_ticket", 85.25),
        ("calculate_average_revenue_per_customer", 170.5),
        ("count_unique_customers", 2),
        ("calculate_cancellation_rate", pytest.approx(100 / 3)),
    ],
)
def test_executes_each_metric_and_returns_numeric_json(sales_data, name, expected):
    result = execute_tool(name, "{}", sales_data)
    decoded = json.loads(result)

    assert decoded == expected
    assert isinstance(decoded, (int, float))
    if name in {"calculate_total_revenue", "calculate_average_ticket"}:
        assert isinstance(decoded, float)


def test_rejects_unknown_tools(sales_data):
    with pytest.raises(UnknownToolError, match="desconhecida"):
        execute_tool("run_arbitrary_code", "{}", sales_data)


@pytest.mark.parametrize("arguments", ["{", "[]", '{"unexpected": 1}', "null"])
def test_rejects_invalid_arguments_before_running_metric(
    monkeypatch, sales_data, arguments
):
    metric = Mock(return_value=0)
    monkeypatch.setitem(TOOL_FUNCTIONS, "count_orders", metric)

    with pytest.raises(InvalidToolArgumentsError):
        execute_tool("count_orders", arguments, sales_data)

    metric.assert_not_called()
