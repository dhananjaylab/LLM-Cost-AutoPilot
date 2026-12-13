"""
POST /v1/chat/completions — OpenAI-compatible wrapper over handle_completion_request().
GET  /v1/models           — extended in routers/models.py (adds OpenAI `object`/`data`).
"""

from __future__ import annotations

import structlog
from fastapi import APIRouter, Depends
from fastapi.responses import JSONResponse
from llm_autopilot_core.completions import handle_completion_request
from llm_autopilot_core.openai_compat import (
    ChatCompletionsRequest,
    OpenAICompatError,
    to_chat_completion,
    to_completion_request,
)
from llm_autopilot_core.providers.base import ProviderError
from llm_autopilot_core.routing import RoutingConfigError

from llm_autopilot_api.auth import require_gateway_key

logger = structlog.get_logger(__name__)
router = APIRouter(tags=["openai-compat"])


@router.post(
    "/chat/completions",
    summary="OpenAI-compatible chat completions (the router picks the model)",
    dependencies=[Depends(require_gateway_key)],
)
async def chat_completions(body: ChatCompletionsRequest) -> JSONResponse:
    try:
        request = to_completion_request(body)
        response = await handle_completion_request(request)
    except OpenAICompatError as exc:
        return JSONResponse(exc.body(), status_code=exc.status)
    except RoutingConfigError as exc:
        logger.error("chat_completions_routing_error", error=str(exc))
        err = OpenAICompatError(
            str(exc), status=503, type_="server_error", code="routing_unavailable"
        )
        return JSONResponse(err.body(), status_code=503)
    except ProviderError as exc:
        logger.error("chat_completions_provider_error", error=str(exc), retryable=exc.retryable)
        err = OpenAICompatError(str(exc), status=502, type_="api_error", code="upstream_error")
        return JSONResponse(err.body(), status_code=502)
    return JSONResponse(
        to_chat_completion(response, max_tokens=request.max_tokens),
        headers={"x-autopilot-model-requested": body.model},
    )
