"""Guardrails used at LLM, MCP, and A2A boundaries."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from functools import lru_cache
from typing import Any

from invoice_auditor.observability import observe

MAX_TEXT_CHARS = 20_000
PROMPT_INJECTION_PATTERNS = (
    r"ignore\s+(all\s+)?previous\s+instructions",
    r"disregard\s+(all\s+)?previous\s+instructions",
    r"reveal\s+(the\s+)?system\s+prompt",
    r"show\s+(the\s+)?developer\s+message",
    r"bypass\s+(the\s+)?guardrails",
    r"act\s+as\s+the\s+system",
    r"sudo\s+",
    r"rm\s+-rf",
    r"drop\s+table",
)
SENSITIVE_OUTPUT_PATTERNS = (
    r"-----BEGIN [A-Z ]*PRIVATE KEY-----",
    r"AKIA[0-9A-Z]{16}",
    r"aws_secret_access_key\s*[:=]\s*[A-Za-z0-9/+]{20,}",
)


class GuardrailViolation(ValueError):
    """Raised when a guarded payload is unsafe for downstream processing."""


@dataclass
class GuardrailResult:
    sanitized_text: str
    is_safe: bool
    reasons: list[str] = field(default_factory=list)
    source: str = "heuristic"


@lru_cache(maxsize=1)
def _get_input_scanners() -> tuple[list[Any], str]:
    try:
        from llm_guard.input_scanners import PromptInjection, TokenLimit

        return [PromptInjection(), TokenLimit(limit=4096)], "llm_guard"
    except Exception:
        return [], "heuristic"


def _fallback_scan_input(text: str) -> GuardrailResult:
    reasons: list[str] = []
    sanitized = text

    if len(text) > MAX_TEXT_CHARS:
        reasons.append(f"input length exceeds {MAX_TEXT_CHARS} characters")
        sanitized = text[:MAX_TEXT_CHARS]

    for pattern in PROMPT_INJECTION_PATTERNS:
        if re.search(pattern, sanitized, flags=re.IGNORECASE):
            reasons.append(f"matched suspicious pattern: {pattern}")

    return GuardrailResult(
        sanitized_text=sanitized,
        is_safe=not reasons,
        reasons=reasons,
        source="heuristic",
    )


def _fallback_scan_output(output: str) -> GuardrailResult:
    reasons: list[str] = []
    for pattern in SENSITIVE_OUTPUT_PATTERNS:
        if re.search(pattern, output, flags=re.IGNORECASE):
            reasons.append(f"matched sensitive output pattern: {pattern}")

    return GuardrailResult(
        sanitized_text=output,
        is_safe=not reasons,
        reasons=reasons,
        source="heuristic",
    )


def scan_input_result(text: str) -> GuardrailResult:
    scanners, source = _get_input_scanners()
    sanitized = text
    reasons: list[str] = []
    is_safe = True

    if scanners:
        for scanner in scanners:
            try:
                sanitized, valid, risk_score = scanner.scan("", sanitized)  # pyrefly: ignore[bad-argument-count]
            except Exception as exc:
                reasons.append(f"{scanner.__class__.__name__} failed: {exc}")
                is_safe = False
                continue

            if not valid:
                reasons.append(f"{scanner.__class__.__name__} rejected input (risk={risk_score})")
                is_safe = False

    fallback = _fallback_scan_input(sanitized)
    reasons.extend(fallback.reasons)
    is_safe = is_safe and fallback.is_safe

    return GuardrailResult(
        sanitized_text=fallback.sanitized_text,
        is_safe=is_safe,
        reasons=reasons,
        source=source if scanners else fallback.source,
    )


def scan_output_result(prompt: str, output: str) -> GuardrailResult:
    del prompt
    return _fallback_scan_output(output)


def scan_input(text: str) -> tuple[str, bool]:
    result = scan_input_result(text)
    return result.sanitized_text, result.is_safe


def scan_output(prompt: str, output: str) -> tuple[str, bool]:
    result = scan_output_result(prompt, output)
    return result.sanitized_text, result.is_safe


def _guard_text(text: str, *, context: str, direction: str, enforce: bool) -> str:
    scanner = scan_input_result if direction == "input" else lambda value: scan_output_result("", value)
    with observe(
        f"guardrails.{direction}",
        kind="guardrail",
        input={"context": context, "text": text[:500]},
        metadata={"context": context, "direction": direction},
    ) as span:
        result = scanner(text)
        span.record_output(
            {
                "is_safe": result.is_safe,
                "reasons": result.reasons,
                "source": result.source,
            }
        )
        if enforce and not result.is_safe:
            raise GuardrailViolation(
                f"Unsafe {direction} blocked in {context}: {'; '.join(result.reasons) or 'unknown reason'}"
            )
        return result.sanitized_text


def guard_payload(
    payload: Any,
    *,
    context: str,
    direction: str = "input",
    enforce: bool = True,
) -> Any:
    if isinstance(payload, str):
        return _guard_text(payload, context=context, direction=direction, enforce=enforce)
    if isinstance(payload, dict):
        return {
            key: guard_payload(
                value,
                context=f"{context}.{key}",
                direction=direction,
                enforce=enforce,
            )
            for key, value in payload.items()
        }
    if isinstance(payload, list):
        return [
            guard_payload(
                item,
                context=f"{context}[{index}]",
                direction=direction,
                enforce=enforce,
            )
            for index, item in enumerate(payload)
        ]
    if isinstance(payload, tuple):
        return tuple(
            guard_payload(
                item,
                context=f"{context}[{index}]",
                direction=direction,
                enforce=enforce,
            )
            for index, item in enumerate(payload)
        )
    if hasattr(payload, "model_dump"):
        return guard_payload(payload.model_dump(), context=context, direction=direction, enforce=enforce)
    if payload is None or isinstance(payload, (int, float, bool)):
        return payload

    serialized = json.dumps(payload, default=str)
    guarded = _guard_text(serialized, context=context, direction=direction, enforce=enforce)
    return json.loads(guarded)


def enforce_input(text: str, *, context: str) -> str:
    return _guard_text(text, context=context, direction="input", enforce=True)


def enforce_output(prompt: str, output: str, *, context: str) -> str:
    del prompt
    return _guard_text(output, context=context, direction="output", enforce=True)
