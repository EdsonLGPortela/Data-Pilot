"""OpenRouter Chat Completions client using the OpenAI SDK."""

from collections.abc import Iterable

from openai import (
    APIConnectionError,
    APIError,
    APIStatusError,
    AuthenticationError,
    OpenAI,
    RateLimitError,
)
from openai.types.chat import (
    ChatCompletionMessage,
    ChatCompletionMessageParam,
    ChatCompletionToolUnionParam,
)

from src.config import OpenRouterConfig, get_openrouter_config


class OpenRouterError(RuntimeError):
    """Base exception for OpenRouter request failures."""


class OpenRouterAuthenticationError(OpenRouterError):
    """Raised when OpenRouter rejects the configured API key."""


class OpenRouterRateLimitError(OpenRouterError):
    """Raised when OpenRouter rate limits a request."""


class OpenRouterConnectionError(OpenRouterError):
    """Raised when a connection to OpenRouter cannot be established."""


class OpenRouterUnavailableError(OpenRouterError):
    """Raised when OpenRouter reports a server-side failure."""


class OpenRouterRequestError(OpenRouterError):
    """Raised for other OpenRouter API failures."""


class OpenRouterResponseError(OpenRouterError):
    """Raised when a completion has no text content."""


def create_openrouter_client(
    config: OpenRouterConfig | None = None,
) -> OpenAI:
    """Create an OpenAI SDK client configured for OpenRouter."""
    settings = config or get_openrouter_config()
    return OpenAI(
        api_key=settings.api_key,
        base_url=settings.base_url,
        timeout=30.0,
    )


def send_chat_completion(
    messages: Iterable[ChatCompletionMessageParam],
) -> str:
    """Send messages to the configured model and return its text response."""
    response = _request_chat_completion(messages)
    if not isinstance(response.content, str):
        raise OpenRouterResponseError(
            "O OpenRouter retornou uma resposta sem conteúdo de texto válido."
        )
    return response.content


def send_chat_completion_with_tools(
    messages: Iterable[ChatCompletionMessageParam],
    tools: Iterable[ChatCompletionToolUnionParam],
) -> ChatCompletionMessage:
    """Send messages with automatic tool selection and return the model message."""
    response = _request_chat_completion(messages, tools=tools)
    if response.tool_calls:
        return response
    if not isinstance(response.content, str):
        raise OpenRouterResponseError(
            "O OpenRouter retornou uma resposta sem conteúdo de texto válido."
        )
    return response


def _request_chat_completion(
    messages: Iterable[ChatCompletionMessageParam],
    tools: Iterable[ChatCompletionToolUnionParam] | None = None,
) -> ChatCompletionMessage:
    """Perform one completion request and translate SDK errors safely."""
    settings = get_openrouter_config()
    client = create_openrouter_client(settings)

    try:
        if tools is None:
            completion = client.chat.completions.create(
                model=settings.model,
                messages=messages,
            )
        else:
            completion = client.chat.completions.create(
                model=settings.model,
                messages=messages,
                tools=tools,
                tool_choice="auto",
            )
    except AuthenticationError:
        raise OpenRouterAuthenticationError(
            "OpenRouter rejeitou a chave de API configurada."
        ) from None
    except RateLimitError:
        raise OpenRouterRateLimitError(
            "O limite de requisições do OpenRouter foi atingido."
        ) from None
    except APIConnectionError:
        raise OpenRouterConnectionError(
            "Não foi possível estabelecer comunicação com o OpenRouter."
        ) from None
    except APIStatusError as error:
        if error.status_code >= 500:
            raise OpenRouterUnavailableError(
                "O serviço OpenRouter está temporariamente indisponível."
            ) from None
        raise OpenRouterRequestError(
            "O OpenRouter não aceitou a solicitação."
        ) from None
    except APIError:
        raise OpenRouterRequestError(
            "Ocorreu uma falha ao enviar a solicitação ao OpenRouter."
        ) from None

    if not completion.choices:
        raise OpenRouterResponseError(
            "O OpenRouter retornou uma resposta sem escolhas."
        )
    return completion.choices[0].message
