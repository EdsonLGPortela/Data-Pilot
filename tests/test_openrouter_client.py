from types import SimpleNamespace
from unittest.mock import MagicMock, Mock

import pytest
from openai import (
    APIConnectionError,
    APIError,
    APIStatusError,
    AuthenticationError,
    OpenAI,
    RateLimitError,
)
from openai.types.chat import ChatCompletionMessageParam

import src.config as config_module
import src.agent.openrouter_client as client_module
from src.agent.openrouter_client import (
    OpenRouterAuthenticationError,
    OpenRouterConnectionError,
    OpenRouterRateLimitError,
    OpenRouterUnavailableError,
    create_openrouter_client,
    send_chat_completion,
)
from src.config import (
    DEFAULT_OPENROUTER_BASE_URL,
    DEFAULT_OPENROUTER_MODEL,
    OpenRouterConfig,
    get_openrouter_config,
)


class _MockAuthenticationError(AuthenticationError):
    def __init__(self):
        Exception.__init__(self, "simulated failure containing test-key")


class _MockRateLimitError(RateLimitError):
    def __init__(self):
        Exception.__init__(self, "simulated failure containing test-key")


class _MockConnectionError(APIConnectionError):
    def __init__(self):
        Exception.__init__(self, "simulated failure containing test-key")


class _MockStatusError(APIStatusError):
    def __init__(self, status_code):
        Exception.__init__(self, "simulated failure containing test-key")
        self.status_code = status_code


class _MockAPIError(APIError):
    def __init__(self):
        Exception.__init__(self, "simulated failure containing test-key")


def test_loads_valid_configuration_with_defaults(monkeypatch):
    monkeypatch.setattr(config_module, "load_dotenv", lambda **_: None)
    monkeypatch.setenv("OPENROUTER_API_KEY", "test-key")
    monkeypatch.delenv("OPENROUTER_BASE_URL", raising=False)
    monkeypatch.delenv("OPENROUTER_MODEL", raising=False)

    config = get_openrouter_config()

    assert config.api_key == "test-key"
    assert config.base_url == DEFAULT_OPENROUTER_BASE_URL
    assert config.model == DEFAULT_OPENROUTER_MODEL
    assert "test-key" not in repr(config)


def test_missing_api_key_raises_clear_error_without_exposing_key(monkeypatch):
    monkeypatch.setattr(config_module, "load_dotenv", lambda **_: None)
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)

    with pytest.raises(ValueError, match="OPENROUTER_API_KEY") as error:
        get_openrouter_config()

    assert "test-key" not in str(error.value)


def test_creates_openai_client_with_30_second_timeout(monkeypatch):
    settings = OpenRouterConfig(api_key="test-key")
    expected_client = MagicMock(spec=OpenAI)
    openai_constructor = Mock(return_value=expected_client)
    monkeypatch.setattr(client_module, "get_openrouter_config", lambda: settings)
    monkeypatch.setattr(client_module, "OpenAI", openai_constructor)

    client = create_openrouter_client()

    assert client is expected_client
    openai_constructor.assert_called_once_with(
        api_key="test-key",
        base_url=DEFAULT_OPENROUTER_BASE_URL,
        timeout=30.0,
    )


def test_sends_messages_to_configured_model_and_returns_content(monkeypatch):
    messages: list[ChatCompletionMessageParam] = [
        {"role": "user", "content": "Olá"}
    ]
    settings, client = _configure_client(monkeypatch)
    client.chat.completions.create.return_value = SimpleNamespace(
        choices=[
            SimpleNamespace(
                message=SimpleNamespace(content="Resposta de teste")
            )
        ]
    )
    monkeypatch.setattr(client_module, "get_openrouter_config", lambda: settings)
    monkeypatch.setattr(
        client_module, "create_openrouter_client", lambda _: client
    )

    result = send_chat_completion(messages)

    assert result == "Resposta de teste"
    client.chat.completions.create.assert_called_once_with(
        model="test-model",
        messages=messages,
    )


@pytest.mark.parametrize(
    ("sdk_error", "expected_error"),
    [
        (
            _MockAuthenticationError(),
            OpenRouterAuthenticationError,
        ),
        (_MockRateLimitError(), OpenRouterRateLimitError),
        (_MockStatusError(503), OpenRouterUnavailableError),
    ],
)
def test_maps_api_errors_without_exposing_key(
    monkeypatch, sdk_error, expected_error
):
    _configure_failing_client(monkeypatch, sdk_error)

    with pytest.raises(expected_error) as error:
        send_chat_completion([{"role": "user", "content": "Olá"}])

    assert "test-key" not in str(error.value)


@pytest.mark.parametrize("status_code", [400, 404])
def test_maps_http_client_errors_to_request_error(monkeypatch, status_code):
    _configure_failing_client(monkeypatch, _MockStatusError(status_code))

    with pytest.raises(client_module.OpenRouterRequestError) as error:
        send_chat_completion([{"role": "user", "content": "Olá"}])

    assert "test-key" not in str(error.value)


def test_maps_generic_api_error_to_request_error(monkeypatch):
    _configure_failing_client(monkeypatch, _MockAPIError())

    with pytest.raises(client_module.OpenRouterRequestError) as error:
        send_chat_completion([{"role": "user", "content": "Olá"}])

    assert "test-key" not in str(error.value)


def test_maps_connection_errors_without_exposing_key(monkeypatch):
    sdk_error = _MockConnectionError()
    _configure_failing_client(monkeypatch, sdk_error)

    with pytest.raises(OpenRouterConnectionError) as error:
        send_chat_completion([{"role": "user", "content": "Olá"}])

    assert "test-key" not in str(error.value)


def test_rejects_response_without_choices(monkeypatch):
    _, client = _configure_client(monkeypatch)
    client.chat.completions.create.return_value = SimpleNamespace(choices=[])

    with pytest.raises(client_module.OpenRouterResponseError, match="sem escolhas"):
        send_chat_completion([{"role": "user", "content": "Olá"}])


@pytest.mark.parametrize("content", [None, 123])
def test_rejects_non_text_response_content(monkeypatch, content):
    _, client = _configure_client(monkeypatch)
    client.chat.completions.create.return_value = _completion(content)

    with pytest.raises(
        client_module.OpenRouterResponseError,
        match="conteúdo de texto válido",
    ):
        send_chat_completion([{"role": "user", "content": "Olá"}])


def _completion(content):
    return SimpleNamespace(
        choices=[
            SimpleNamespace(message=SimpleNamespace(content=content))
        ]
    )


def _configure_failing_client(monkeypatch, sdk_error):
    _, client = _configure_client(monkeypatch)
    client.chat.completions.create.side_effect = sdk_error


def _configure_client(monkeypatch, model="test-model"):
    settings = OpenRouterConfig(api_key="test-key", model=model)
    client = MagicMock(spec=OpenAI)
    monkeypatch.setattr(client_module, "get_openrouter_config", lambda: settings)
    monkeypatch.setattr(
        client_module, "create_openrouter_client", lambda _: client
    )
    return settings, client
