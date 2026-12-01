import json
import logging
from collections.abc import Mapping
from http import HTTPStatus
from typing import Any

import httpx
from fastapi import Request as FastAPIRequest
from fastapi.responses import Response as FastAPIResponse
from openai import AsyncAzureOpenAI, AsyncBedrockOpenAI, AsyncOpenAI
from openai._models import FinalRequestOptions

from aidial_adapter_openai.configuration.app_config import DeploymentAPIType
from aidial_adapter_openai.configuration.deployment_type import (
    ChatCompletionDeploymentType as D,
)
from aidial_adapter_openai.dial_api.request import get_upstream_endpoint
from aidial_adapter_openai.utils.caching import (
    build_cache_headers,
    get_decisions_breakpoint_path,
)
from aidial_adapter_openai.utils.client import get_client
from aidial_adapter_openai.utils.log_config import logger
from aidial_adapter_openai.utils.parsers import (
    AzureOpenAIEndpoint,
    bad_upstream_endpoint,
    decisions_parser,
    parse_body,
)
from aidial_adapter_openai.utils.passthrough import get_passthrough_headers
from aidial_adapter_openai.utils.request import get_request_app_config
from aidial_adapter_openai.utils.upstream_headers import (
    get_upstream_extra_headers,
)

# Matches the Decisions `prompt_cache_options.ttl` default of "30m",
# the only supported value:
# https://developers.openai.com/api/reference/resources/decisions/methods/create
_DECISIONS_TTL_SEC = 30 * 60


def _get_cache_tokens(content: bytes) -> tuple[int, int]:
    try:
        body = json.loads(content)
    except ValueError:
        return 0, 0

    usage = body.get("usage") if isinstance(body, dict) else None
    details = (
        usage.get("input_tokens_details") if isinstance(usage, dict) else None
    )
    if not isinstance(details, dict):
        return 0, 0

    def _get_tokens(field: str) -> int:
        tokens = details.get(field)
        return tokens if isinstance(tokens, int) else 0

    return _get_tokens("cached_tokens"), _get_tokens("cache_write_tokens")


async def _get_cache_headers(
    request: FastAPIRequest, request_body: Mapping[str, Any], content: bytes
) -> dict[str, str] | None:
    cache_read_tokens, cache_write_tokens = _get_cache_tokens(content)
    if cache_read_tokens > 0 or cache_write_tokens > 0:
        return await build_cache_headers(
            request_headers=request.headers,
            breakpoint_path=get_decisions_breakpoint_path(request_body),
            ttl_sec=_DECISIONS_TTL_SEC,
        )
    return None


async def decisions_create(request: FastAPIRequest) -> FastAPIResponse:
    request_body = await parse_body(request)
    upstream_endpoint = get_upstream_endpoint(request.headers)
    upstream_extra_headers = get_upstream_extra_headers(request.headers)

    endpoint = decisions_parser.parse(upstream_endpoint)
    # Checked before the client is built, since the dated Azure client
    # would fail first for the lack of api-version
    if isinstance(endpoint, AzureOpenAIEndpoint):
        raise bad_upstream_endpoint(
            "Only v1 API upstream endpoints are supported for Decisions API deployments"
        )

    client = await get_client(
        request=request,
        deployment_id=request_body.get_str("model"),
        deployment=DeploymentAPIType(
            deployment_type=D.DECISIONS_API, endpoint=endpoint
        ),
        app_config=get_request_app_config(request),
        extra_headers=upstream_extra_headers,
        api_version=None,
    )
    if not isinstance(
        client, AsyncAzureOpenAI | AsyncOpenAI | AsyncBedrockOpenAI
    ):
        raise ValueError(
            f"Unexpected client for the deployment backed by Decisions API - {type(client)}"
        )

    response = await client.request(
        cast_to=httpx.Response,
        options=FinalRequestOptions.construct(
            method="post",
            url="/decisions",
            json_data=await request.body(),
        ),
        stream=False,
    )
    content = await response.aread()

    headers = get_passthrough_headers(response)
    if response.status_code == HTTPStatus.OK:
        body = request_body.unwrap_dict()
        headers |= await _get_cache_headers(request, body, content) or {}

    if logger.isEnabledFor(logging.DEBUG):
        logger.debug(f"response: {content.decode(errors='replace')}")

    return FastAPIResponse(
        content=content, status_code=response.status_code, headers=headers
    )
