"""Tool-using assistant for questions about cleaned sales data."""

import json
from collections.abc import Sequence

import pandas as pd
from openai.types.chat import (
    ChatCompletionAssistantMessageParam,
    ChatCompletionMessageParam,
    ChatCompletionMessageToolCallUnion,
    ChatCompletionToolMessageParam,
)

from src.agent.openrouter_client import (
    send_chat_completion_with_tools,
)
from src.agent.tools import (
    TOOL_DEFINITIONS,
    ToolDispatchError,
    execute_tool,
)

SYSTEM_INSTRUCTIONS = (
    "Você é o assistente de análise de vendas do Data Pilot. "
    "Responda em português, com clareza e concisão. "
    "Para qualquer indicador numérico sobre as vendas, use as ferramentas "
    "disponíveis e baseie a resposta somente nos resultados retornados por elas. "
    "Nunca invente, estime ou recalcule métricas. "
    "As ferramentas não recebem argumentos. Se os indicadores disponíveis não "
    "responderem à pergunta, explique essa limitação sem criar números."
)
MAX_TOOL_ITERATIONS = 5


class AssistantError(RuntimeError):
    """Base exception for assistant execution errors."""


class AssistantResponseError(AssistantError):
    """Raised when the model response cannot be used."""


class AssistantIterationLimitError(AssistantError):
    """Raised when the model exceeds the allowed tool execution rounds."""


def run_sales_assistant(
    question: str,
    sales: pd.DataFrame,
    conversation_history: Sequence[ChatCompletionMessageParam] = (),
) -> str:
    """Answer a sales question using only registered metric tools."""
    messages: list[ChatCompletionMessageParam] = [
        {"role": "system", "content": SYSTEM_INSTRUCTIONS},
        *conversation_history,
        {"role": "user", "content": question},
    ]

    for iteration in range(MAX_TOOL_ITERATIONS + 1):
        response = send_chat_completion_with_tools(
            list(messages),
            tools=TOOL_DEFINITIONS,
        )
        tool_calls = response.tool_calls or []
        if not tool_calls:
            if not isinstance(response.content, str) or not response.content.strip():
                raise AssistantResponseError(
                    "O assistente retornou uma resposta sem conteúdo."
                )
            return response.content

        if iteration == MAX_TOOL_ITERATIONS:
            raise AssistantIterationLimitError(
                "O assistente excedeu o limite de execuções de ferramentas."
            )

        assistant_message = _build_assistant_tool_message(response.content, tool_calls)
        messages.append(assistant_message)
        for tool_call in tool_calls:
            tool_result = _run_tool_call(tool_call, sales)
            messages.append(
                ChatCompletionToolMessageParam(
                    role="tool",
                    tool_call_id=tool_call.id,
                    content=tool_result,
                )
            )

    raise AssistantIterationLimitError(
        "O assistente excedeu o limite de execuções de ferramentas."
    )


def _build_assistant_tool_message(
    content: str | None,
    tool_calls: Sequence[ChatCompletionMessageToolCallUnion],
) -> ChatCompletionAssistantMessageParam:
    calls = []
    for tool_call in tool_calls:
        if tool_call.type != "function":
            raise AssistantResponseError(
                "O assistente retornou um tipo de ferramenta não suportado."
            )
        calls.append(
            {
                "id": tool_call.id,
                "type": "function",
                "function": {
                    "name": tool_call.function.name,
                    "arguments": tool_call.function.arguments,
                },
            }
        )

    message: ChatCompletionAssistantMessageParam = {
        "role": "assistant",
        "tool_calls": calls,
    }
    if content is not None:
        message["content"] = content
    return message


def _run_tool_call(
    tool_call: ChatCompletionMessageToolCallUnion,
    sales: pd.DataFrame,
) -> str:
    if tool_call.type != "function":
        raise AssistantResponseError(
            "O assistente retornou um tipo de ferramenta não suportado."
        )
    try:
        return execute_tool(
            tool_call.function.name,
            tool_call.function.arguments,
            sales,
        )
    except ToolDispatchError as error:
        return json.dumps({"error": str(error)}, ensure_ascii=False)
