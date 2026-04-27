"""Shared LangFuse helpers for tracing workflows, agents, tools, and LLM calls."""

from __future__ import annotations

from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field
from typing import Any, Iterator

from langfuse import Langfuse

from invoice_auditor.config import LANGFUSE_HOST, LANGFUSE_PUBLIC_KEY, LANGFUSE_SECRET_KEY

_langfuse: Langfuse | None = None
_legacy_trace_ctx: ContextVar[Any | None] = ContextVar("legacy_langfuse_trace", default=None)
_legacy_observation_ctx: ContextVar[Any | None] = ContextVar("legacy_langfuse_observation", default=None)


def langfuse_enabled() -> bool:
    return bool(LANGFUSE_PUBLIC_KEY and LANGFUSE_SECRET_KEY)


def get_langfuse() -> Langfuse | None:
    global _langfuse
    if _langfuse is None and langfuse_enabled():
        _langfuse = Langfuse(
            public_key=LANGFUSE_PUBLIC_KEY,
            secret_key=LANGFUSE_SECRET_KEY,
            host=LANGFUSE_HOST,
        )
    return _langfuse


def _clean(mapping: dict[str, Any]) -> dict[str, Any]:
    return {key: value for key, value in mapping.items() if value is not None}


def _merge_metadata(base: dict[str, Any] | None, extra: dict[str, Any] | None) -> dict[str, Any]:
    merged: dict[str, Any] = {}
    if base:
        merged.update(base)
    if extra:
        merged.update(extra)
    return merged


def _map_kind(kind: str) -> str:
    kind_map = {
        "workflow": "chain",
        "agent": "agent",
        "tool": "tool",
        "guardrail": "guardrail",
        "generation": "generation",
        "retriever": "retriever",
        "evaluator": "evaluator",
        "chain": "chain",
        "span": "span",
    }
    return kind_map.get(kind, "span")


def _normalize_usage(usage: Any) -> dict[str, int] | None:
    if usage is None:
        return None
    if hasattr(usage, "model_dump"):
        usage = usage.model_dump()
    elif hasattr(usage, "dict"):
        usage = usage.dict()
    elif not isinstance(usage, dict):
        usage = {
            key: getattr(usage, key)
            for key in ("prompt_tokens", "completion_tokens", "total_tokens")
            if hasattr(usage, key)
        }

    if not isinstance(usage, dict):
        return None

    normalized = {
        "input": int(usage.get("prompt_tokens", 0) or usage.get("input_tokens", 0) or 0),
        "output": int(usage.get("completion_tokens", 0) or usage.get("output_tokens", 0) or 0),
        "total": int(usage.get("total_tokens", 0) or 0),
    }
    return {key: value for key, value in normalized.items() if value}


@dataclass
class ObservationHandle:
    observation: Any | None = None
    kind: str = "span"
    initial_input: Any = None
    initial_metadata: dict[str, Any] = field(default_factory=dict)
    initial_model: str | None = None
    initial_model_parameters: dict[str, Any] | None = None
    output: Any = None
    metadata: dict[str, Any] = field(default_factory=dict)
    updated_input: Any = None
    status_message: str | None = None
    level: str | None = None
    usage: Any = None
    model: str | None = None
    model_parameters: dict[str, Any] | None = None

    def record_output(self, output: Any) -> None:
        self.output = output

    def record_input(self, payload: Any) -> None:
        self.updated_input = payload

    def add_metadata(self, **metadata: Any) -> None:
        self.metadata.update({key: value for key, value in metadata.items() if value is not None})

    def record_status(self, message: str, level: str = "DEFAULT") -> None:
        self.status_message = message
        self.level = level

    def record_usage(self, usage: Any) -> None:
        self.usage = usage

    def record_model(
        self,
        model: str | None = None,
        model_parameters: dict[str, Any] | None = None,
    ) -> None:
        if model:
            self.model = model
        if model_parameters:
            self.model_parameters = model_parameters


def _build_update_kwargs(handle: ObservationHandle) -> dict[str, Any]:
    merged_metadata = _merge_metadata(handle.initial_metadata, handle.metadata)
    final_input = handle.updated_input if handle.updated_input is not None else handle.initial_input
    final_model = handle.model or handle.initial_model
    final_model_parameters = handle.model_parameters or handle.initial_model_parameters

    update_kwargs = _clean(
        {
            "input": final_input,
            "output": handle.output,
            "metadata": merged_metadata or None,
            "level": handle.level,
            "status_message": handle.status_message,
        }
    )

    if handle.kind == "generation":
        update_kwargs.update(
            _clean(
                {
                    "model": final_model,
                    "model_parameters": final_model_parameters,
                    "usage_details": _normalize_usage(handle.usage),
                }
            )
        )

    return update_kwargs


@contextmanager
def _observe_modern(
    client: Langfuse,
    name: str,
    *,
    kind: str,
    input: Any = None,
    metadata: dict[str, Any] | None = None,
    model: str | None = None,
    model_parameters: dict[str, Any] | None = None,
) -> Iterator[ObservationHandle]:
    observation_kind = _map_kind(kind)
    context_manager = client.start_as_current_observation(
        name=name,
        as_type=observation_kind,
        input=input,
        metadata=_merge_metadata(metadata, {"kind": kind}),
        model=model,
        model_parameters=model_parameters,
        end_on_exit=False,
    )

    with context_manager as observation:
        handle = ObservationHandle(
            observation=observation,
            kind=observation_kind,
            initial_input=input,
            initial_metadata=metadata or {},
            initial_model=model,
            initial_model_parameters=model_parameters,
        )
        try:
            yield handle
        except Exception as exc:
            handle.record_output({"error": str(exc)})
            handle.record_status(str(exc), level="ERROR")
            raise
        finally:
            observation.update(**_build_update_kwargs(handle))
            observation.end()


@contextmanager
def _observe_legacy(
    client: Langfuse,
    name: str,
    *,
    kind: str,
    input: Any = None,
    metadata: dict[str, Any] | None = None,
    model: str | None = None,
    model_parameters: dict[str, Any] | None = None,
) -> Iterator[ObservationHandle]:
    trace = _legacy_trace_ctx.get()
    parent = _legacy_observation_ctx.get()
    root_created = False

    if trace is None:
        trace = client.trace(
            name=name,
            input=input,
            metadata=_merge_metadata(metadata, {"root_kind": kind}),
        )
        root_created = True

    parent_client = parent or trace
    observation_metadata = _merge_metadata(metadata, {"kind": kind})
    observation_kind = _map_kind(kind)

    if observation_kind == "generation":
        observation = parent_client.generation(
            name=name,
            model=model,
            input=input,
            metadata=observation_metadata,
            model_parameters=model_parameters,
        )
    else:
        observation = parent_client.span(
            name=name,
            input=input,
            metadata=observation_metadata,
        )

    trace_token = _legacy_trace_ctx.set(trace)
    observation_token = _legacy_observation_ctx.set(observation)
    handle = ObservationHandle(
        observation=observation,
        kind=observation_kind,
        initial_input=input,
        initial_metadata=metadata or {},
        initial_model=model,
        initial_model_parameters=model_parameters,
    )

    try:
        yield handle
    except Exception as exc:
        handle.record_output({"error": str(exc)})
        handle.record_status(str(exc), level="ERROR")
        raise
    finally:
        observation.end(**_clean(_build_update_kwargs(handle)))
        if root_created:
            trace.update(
                **_clean(
                    {
                        "input": handle.updated_input if handle.updated_input is not None else handle.initial_input,
                        "output": handle.output,
                        "metadata": _merge_metadata(handle.initial_metadata, handle.metadata) or None,
                    }
                )
            )
        _legacy_observation_ctx.reset(observation_token)
        _legacy_trace_ctx.reset(trace_token)


@contextmanager
def observe(
    name: str,
    *,
    kind: str = "span",
    input: Any = None,
    metadata: dict[str, Any] | None = None,
    model: str | None = None,
    model_parameters: dict[str, Any] | None = None,
) -> Iterator[ObservationHandle]:
    client = get_langfuse()
    if client is None:
        yield ObservationHandle(
            kind=_map_kind(kind),
            initial_input=input,
            initial_metadata=metadata or {},
            initial_model=model,
            initial_model_parameters=model_parameters,
        )
        return

    if hasattr(client, "start_as_current_observation"):
        with _observe_modern(
            client,
            name,
            kind=kind,
            input=input,
            metadata=metadata,
            model=model,
            model_parameters=model_parameters,
        ) as handle:
            yield handle
        return

    if hasattr(client, "trace"):
        with _observe_legacy(
            client,
            name,
            kind=kind,
            input=input,
            metadata=metadata,
            model=model,
            model_parameters=model_parameters,
        ) as handle:
            yield handle
        return

    yield ObservationHandle(
        kind=_map_kind(kind),
        initial_input=input,
        initial_metadata=metadata or {},
        initial_model=model,
        initial_model_parameters=model_parameters,
    )


def flush() -> None:
    client = get_langfuse()
    if client is not None and hasattr(client, "flush"):
        client.flush()
