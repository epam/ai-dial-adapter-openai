import anthropic
import httpx
import pytest
from aidial_sdk.exceptions import HTTPException as DialException

from aidial_adapter_openai.exceptions.handlers import to_adapter_exception


def _status_error(
    status: int, body: dict, headers: dict[str, str] | None = None
) -> anthropic.APIStatusError:
    response = httpx.Response(
        status,
        json=body,
        headers=headers,
        request=httpx.Request("POST", "https://api.anthropic.com/v1/messages"),
    )
    client = anthropic.AsyncAnthropic(api_key="test")
    return client._make_status_error_from_response(response)


@pytest.mark.parametrize("status", [400, 404, 429])
def test_upstream_status_is_preserved(status: int):
    body = {
        "type": "error",
        "error": {"type": "api_error", "message": "model: foo"},
    }
    exc = to_adapter_exception(_status_error(status, body))
    assert isinstance(exc, DialException)
    assert exc.status_code == status
    assert exc.message == "model: foo"


def test_retry_after_is_forwarded():
    body = {
        "type": "error",
        "error": {"type": "rate_limit_error", "message": "slow down"},
    }
    exc = to_adapter_exception(_status_error(429, body, {"Retry-After": "3"}))
    assert isinstance(exc, DialException)
    assert exc.status_code == 429
    assert exc.headers == {"Retry-After": "3"}
