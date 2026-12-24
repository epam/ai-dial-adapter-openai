import logging

import pytest

from aidial_adapter_openai.dial_api.state import (
    get_message_content_from_state,
)


def _message(state: dict | None) -> dict:
    message: dict = {"role": "assistant", "content": "hello"}
    if state is not None:
        message["custom_content"] = {"state": state}
    return message


def test_no_state():
    assert get_message_content_from_state(0, _message(None)) is None  # type: ignore


def test_valid_state():
    item = {
        "type": "message",
        "id": "msg_1",
        "role": "assistant",
        "status": "completed",
        "content": [{"type": "output_text", "text": "hi", "annotations": []}],
    }
    state = {"responses_output": [item]}
    assert get_message_content_from_state(0, _message(state)) == [item]  # type: ignore


def test_foreign_state(caplog: pytest.LogCaptureFixture):
    state = {"gemini_message_content": [{"text": "hi"}]}

    with caplog.at_level(logging.ERROR):
        assert get_message_content_from_state(0, _message(state)) is None  # type: ignore

    assert caplog.records == []


def test_invalid_responses_state(caplog: pytest.LogCaptureFixture):
    state = {"responses_output": [{"type": "no-such-item"}]}

    with caplog.at_level(logging.ERROR):
        assert get_message_content_from_state(6, _message(state)) is None  # type: ignore

    assert (
        "Invalid state at the path 'messages[6].custom_content.state'"
        in caplog.text
    )
