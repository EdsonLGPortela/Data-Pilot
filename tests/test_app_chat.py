from pathlib import Path
from unittest.mock import Mock

import src.agent.assistant as assistant_module
from src.agent.openrouter_client import OpenRouterError
from streamlit.testing.v1 import AppTest


def test_failed_question_is_not_persisted_or_sent_with_next_question(monkeypatch):
    run_assistant = Mock(
        side_effect=[
            OpenRouterError("simulated failure"),
            "Resposta para a próxima pergunta.",
            "Resposta seguinte.",
        ]
    )
    monkeypatch.setattr(
        assistant_module, "run_sales_assistant", run_assistant
    )
    app_path = Path(__file__).resolve().parents[1] / "app.py"
    app = AppTest.from_file(app_path).run()
    app.radio[0].set_value("Converse com os dados").run()

    app.chat_input[0].set_value("Pergunta que falhou").run()

    assert app.session_state["data_pilot_chat_history"] == []
    assert len(app.error) == 1
    assert any(item.value == "Pergunta que falhou" for item in app.markdown)

    app.chat_input[0].set_value("Pergunta após falha").run()

    assert run_assistant.call_args_list[1].kwargs["conversation_history"] == []
    assert app.session_state["data_pilot_chat_history"] == [
        {"role": "user", "content": "Pergunta após falha"},
        {"role": "assistant", "content": "Resposta para a próxima pergunta."},
    ]
    assert not any(item.value == "Pergunta que falhou" for item in app.markdown)

    app.chat_input[0].set_value("Pergunta seguinte").run()

    assert run_assistant.call_args_list[2].kwargs["conversation_history"] == [
        {"role": "user", "content": "Pergunta após falha"},
        {"role": "assistant", "content": "Resposta para a próxima pergunta."},
    ]
