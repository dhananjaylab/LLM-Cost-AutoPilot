"""
Verification decision logic, parameterised on `send_fn` so it can run inline
or under ReplaySender (Batch API). Pure: no DB, cache or metric side effects —
callers apply those once, on the final outcome. Mirrors
worker/tasks/verification._verify_response_async minus timeouts (a batch has
no per-call latency budget) and minus persistence.
"""

from __future__ import annotations

from dataclasses import dataclass
from uuid import UUID

from llm_autopilot_core.classifier.features import feature_vector
from llm_autopilot_core.providers.base import ProviderError
from llm_autopilot_core.registry import get_model
from llm_autopilot_core.routing import (
    RoutingConfig,
    RoutingConfigError,
    select_model_for_tier,
)
from llm_autopilot_core.schemas import (
    ComplexityTier,
    EscalationReason,
    Provider,
    VerificationResult,
    VerificationStatus,
)
from llm_autopilot_core.verification.scoring import (
    SendRequestFn,
    get_threshold_for_category,
    is_self_judge,
    score_response,
)
from llm_autopilot_core.verification.task_category import classify_task_category


@dataclass(frozen=True)
class VerificationOutcome:
    result: VerificationResult
    escalated_provider: Provider | None = None


async def run_verification(
    *,
    request_id: str,
    prompt: str,
    original_response: str,
    model_id: str,
    provider: str,
    complexity_tier: str,
    classifier_confidence: float,
    routing_config: RoutingConfig,
    judge_model_key: str,
    default_threshold: float,
    send_fn: SendRequestFn,
) -> VerificationOutcome:
    judge_config = get_model(judge_model_key)
    if judge_config is None:
        raise RoutingConfigError(f"judge model '{judge_model_key}' not in MODEL_REGISTRY")
    tier = ComplexityTier(complexity_tier)
    rid = UUID(request_id)

    def _result(status: VerificationStatus, score: float, **kw: object) -> VerificationResult:
        return VerificationResult(
            request_id=rid,
            original_model_id=model_id,
            judge_model_id=judge_config.model_id,
            quality_score=score,
            status=status,
            **kw,  # type: ignore[arg-type]
        )

    if is_self_judge(Provider(provider), model_id, judge_config):
        return VerificationOutcome(_result(VerificationStatus.SKIPPED, 1.0))

    category = classify_task_category(prompt)
    scoring = await score_response(
        task_category=category,
        prompt=prompt,
        original_response=original_response,
        judge_config=judge_config,
        routing_config=routing_config,
        send_fn=send_fn,
    )
    threshold = get_threshold_for_category(category, default_threshold)
    features = feature_vector(prompt)

    if scoring.quality_score >= threshold:
        return VerificationOutcome(
            _result(VerificationStatus.PASSED, scoring.quality_score, feature_vector=features)
        )

    gap = threshold - scoring.quality_score
    if tier == ComplexityTier.COMPLEX:
        return VerificationOutcome(
            _result(
                VerificationStatus.FAILED,
                scoring.quality_score,
                quality_gap=gap,
                feature_vector=features,
            )
        )

    if scoring.escalation_candidate_content is not None:
        content = scoring.escalation_candidate_content
        esc_model = scoring.escalation_candidate_model_id
        esc_provider = scoring.escalation_candidate_provider
        cost = scoring.escalation_candidate_cost_usd
    else:
        try:
            decision = select_model_for_tier(
                ComplexityTier.COMPLEX, classifier_confidence, routing_config
            )
            cfg = get_model(f"{decision.selected_provider.value}/{decision.selected_model_id}")
            if cfg is None:
                raise RoutingConfigError("escalation target model not found in registry")
            resp = await send_fn(prompt, cfg, max_tokens=1024, temperature=0.7)
        except (ProviderError, RoutingConfigError):
            return VerificationOutcome(
                _result(
                    VerificationStatus.FAILED,
                    scoring.quality_score,
                    quality_gap=gap,
                    escalation_reason=EscalationReason.QUALITY_GAP,
                    feature_vector=features,
                )
            )
        content, esc_model, esc_provider, cost = (
            resp.content,
            cfg.model_id,
            cfg.provider,
            resp.cost_usd,
        )

    return VerificationOutcome(
        _result(
            VerificationStatus.ESCALATED,
            scoring.quality_score,
            quality_gap=gap,
            escalation_reason=EscalationReason.QUALITY_GAP,
            escalated_model_id=esc_model,
            escalated_content=content,
            cost_delta_usd=cost,
            feature_vector=features,
            corrected_tier=ComplexityTier.COMPLEX,
        ),
        escalated_provider=esc_provider,
    )
