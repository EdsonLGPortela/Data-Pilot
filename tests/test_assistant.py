import json
from types import SimpleNamespace
from unittest.mock import MagicMock

import pandas as pd
import pytest
from openai import OpenAI
from openai.types.chat import ChatCompletionMessageParam

import src.agent.assistant as assistant_module
import src.agent.openrouter_client as client_module
from src.agent.assistant import (
    AssistantIterationLimitError,
    AssistantResponseError,
    run_sales_assistant,
)
from src.agent.openrouter_client import OpenRouterRateLimitError
from src.agent.tools import TOOL_DEFINITIONS
from src.config import OpenRouterConfig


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


def _tool_call(call_id, name, arguments="{}"):
    return SimpleNamespace(
        id=call_id,
        type="function",
        function=SimpleNamespace(name=name, arguments=arguments),
    )


def _assistant_message(content=None, tool_calls=None):
    return SimpleNamespace(content=content, tool_calls=tool_calls)


def test_runs_one_tool_and_returns_final_natural_language_answer(
    monkeypatch, sales_data
):
    request_model = MagicMock(
        side_effect=[
            _assistant_message(
                tool_calls=[_tool_call("call-1", "calculate_total_revenue")]
            ),
            _assistant_message(content="A receita total foi R$ 170,50."),
        ]
    )
    monkeypatch.setattr(
        assistant_module, "send_chat_completion_with_tools", request_model
    )
    history: list[ChatCompletionMessageParam] = [
        {"role": "user", "content": "Quantos pedidos foram concluídos?"},
        {"role": "assistant", "content": "Vou consultar os indicadores."},
    ]

    answer = run_sales_assistant(
        "Qual foi a receita total?",
        sales_data,
        conversation_history=history,
    )

    assert answer == "A receita total foi R$ 170,50."
    assert request_model.call_count == 2
    first_messages = request_model.call_args_list[0].args[0]
    assert first_messages[0]["role"] == "system"
    assert first_messages[1:] == history + [
        {"role": "user", "content": "Qual foi a receita total?"}
    ]
    assert request_model.call_args_list[0].kwargs["tools"] == TOOL_DEFINITIONS
    second_messages = request_model.call_args_list[1].args[0]
    assert second_messages[-1]["role"] == "tool"
    assert second_messages[-1]["tool_call_id"] == "call-1"
    assert json.loads(second_messages[-1]["content"]) == 170.5


def test_executes_multiple_tools_and_returns_all_results_to_model(
    monkeypatch, sales_data
):
    request_model = MagicMock(
        side_effect=[
            _assistant_message(
                tool_calls=[
                    _tool_call("call-1", "calculate_total_revenue"),
                    _tool_call("call-2", "count_orders"),
                ]
            ),
            _assistant_message(content="Receita de R$ 170,25 em 3 pedidos."),
        ]
    )
    monkeypatch.setattr(
        assistant_module, "send_chat_completion_with_tools", request_model
    )

    answer = run_sales_assistant("Resuma as vendas.", sales_data)

    assert answer == "Receita de R$ 170,25 em 3 pedidos."
    returned_tools = request_model.call_args_list[1].args[0][-2:]
    assert [item["tool_call_id"] for item in returned_tools] == [
        "call-1",
        "call-2",
    ]
    assert [json.loads(item["content"]) for item in returned_tools] == [
        170.5,
        3,
    ]


def test_executes_average_revenue_per_customer_tool(
    monkeypatch, sales_data
):
    request_model = MagicMock(
        side_effect=[
            _assistant_message(
                tool_calls=[
                    _tool_call(
                        "call-1",
                        "calculate_average_revenue_per_customer",
                    )
                ]
            ),
            _assistant_message(
                content="A receita média por cliente foi R$ 170,50."
            ),
        ]
    )
    monkeypatch.setattr(
        assistant_module, "send_chat_completion_with_tools", request_model
    )

    answer = run_sales_assistant(
        "Qual é a receita média por cliente?", sales_data
    )

    assert answer == "A receita média por cliente foi R$ 170,50."
    returned_tool = request_model.call_args_list[1].args[0][-1]
    assert returned_tool["tool_call_id"] == "call-1"
    assert json.loads(returned_tool["content"]) == 170.5


def test_propagates_sanitized_openrouter_failures(monkeypatch, sales_data):
    monkeypatch.setattr(
        assistant_module,
        "send_chat_completion_with_tools",
        MagicMock(side_effect=OpenRouterRateLimitError("Limite atingido.")),
    )

    with pytest.raises(OpenRouterRateLimitError, match="Limite atingido"):
        run_sales_assistant("Qual foi a receita?", sales_data)


@pytest.mark.parametrize(
    "response",
    [
        _assistant_message(content=None),
        _assistant_message(content=""),
    ],
)
def test_rejects_responses_without_text_or_tool_calls(
    monkeypatch, sales_data, response
):
    monkeypatch.setattr(
        assistant_module,
        "send_chat_completion_with_tools",
        MagicMock(return_value=response),
    )

    with pytest.raises(AssistantResponseError):
        run_sales_assistant("Qual foi a receita?", sales_data)


def test_stops_after_maximum_tool_iterations(monkeypatch, sales_data):
    monkeypatch.setattr(assistant_module, "MAX_TOOL_ITERATIONS", 1)
    request_model = MagicMock(
        return_value=_assistant_message(
            tool_calls=[_tool_call("call-1", "count_orders")]
        )
    )
    monkeypatch.setattr(
        assistant_module, "send_chat_completion_with_tools", request_model
    )

    with pytest.raises(AssistantIterationLimitError):
        run_sales_assistant("Quantos pedidos existem?", sales_data)

    assert request_model.call_count == 2


def test_tool_enabled_client_uses_auto_tool_choice(monkeypatch):
    settings = OpenRouterConfig(api_key="test-key")
    client = MagicMock(spec=OpenAI)
    response_message = _assistant_message(content="Resposta sem ferramenta.")
    client.chat.completions.create.return_value = SimpleNamespace(
        choices=[SimpleNamespace(message=response_message)]
    )
    monkeypatch.setattr(client_module, "get_openrouter_config", lambda: settings)
    monkeypatch.setattr(
        client_module, "create_openrouter_client", lambda _: client
    )
    messages: list[ChatCompletionMessageParam] = [
        {"role": "user", "content": "Qual a receita?"}
    ]

    response = client_module.send_chat_completion_with_tools(
        messages,
        tools=TOOL_DEFINITIONS,
    )

    assert response is response_message
    client.chat.completions.create.assert_called_once_with(
        model=settings.model,
        messages=messages,
        tools=TOOL_DEFINITIONS,
        tool_choice="auto",
    )
