"""Typed agent-to-agent request routing for the invoice auditor."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable
from uuid import uuid4

from pydantic import BaseModel, Field

from invoice_auditor.guardrails import guard_payload
from invoice_auditor.observability import observe


class AgentRequest(BaseModel):
    request_id: str = Field(default_factory=lambda: uuid4().hex)
    sender: str
    recipient: str
    action: str = "run"
    payload: dict[str, Any] = Field(default_factory=dict)
    metadata: dict[str, Any] = Field(default_factory=dict)


class AgentResponse(BaseModel):
    request_id: str
    sender: str
    recipient: str
    status: str
    payload: Any = None
    error: str = ""
    metadata: dict[str, Any] = Field(default_factory=dict)


class AgentCard(BaseModel):
    name: str
    description: str
    framework: str = "langgraph"
    tools: list[str] = Field(default_factory=list)


@dataclass
class AgentSpec:
    card: AgentCard
    handler: Callable[[dict[str, Any]], Any]
    metadata: dict[str, Any] = field(default_factory=dict)


_AGENT_REGISTRY: dict[str, AgentSpec] = {}
_AGENTS_BOOTSTRAPPED = False


def register_agent(
    name: str,
    description: str,
    handler: Callable[[dict[str, Any]], Any],
    *,
    framework: str = "langgraph",
    tools: list[str] | None = None,
    metadata: dict[str, Any] | None = None,
) -> None:
    _AGENT_REGISTRY[name] = AgentSpec(
        card=AgentCard(
            name=name,
            description=description,
            framework=framework,
            tools=tools or [],
        ),
        handler=handler,
        metadata=metadata or {},
    )


def _bootstrap_agents() -> None:
    global _AGENTS_BOOTSTRAPPED
    if _AGENTS_BOOTSTRAPPED:
        return

    from invoice_auditor.agents import (
        business_validation,
        data_validation,
        extractor,
        invoice_monitor,
        rag_augmentation,
        rag_generation,
        rag_indexing,
        rag_reflection,
        rag_retrieval,
        reporting,
        translation,
    )

    register_agent(
        "invoice_monitor",
        "Discovers invoice files waiting for processing.",
        lambda payload: invoice_monitor.run(payload.get("invoices_dir", "")),
        tools=["invoice_watcher_tool"],
    )
    register_agent(
        "extractor",
        "Extracts structured invoice fields from a file.",
        lambda payload: extractor.run(
            payload["file_path"],
            payload.get("language", "en"),
        ),
        tools=["data_harvester_tool"],
    )
    register_agent(
        "translation",
        "Translates invoice fields into English when required.",
        lambda payload: translation.run(
            payload["invoice_data"],
            payload.get("source_language", "en"),
        ),
        tools=["lang_bridge_tool"],
    )
    register_agent(
        "data_validation",
        "Checks invoice completeness against configured rules.",
        lambda payload: data_validation.run(
            payload["invoice_data"],
            payload.get("rules"),
        ),
        tools=["data_completeness_checker_tool"],
    )
    register_agent(
        "business_validation",
        "Validates invoice values against ERP reference data.",
        lambda payload: business_validation.run(
            payload["invoice_data"],
            payload.get("translation_confidence", 1.0),
            completeness_result=payload.get("completeness_result"),
        ),
        tools=["data_completeness_checker_tool", "business_validation_tool"],
    )
    register_agent(
        "reporting",
        "Generates final audit reports and persisted report assets.",
        lambda payload: reporting.run(
            payload["invoice_data"],
            payload["validation_result"],
            payload.get("invoice_file", ""),
            completeness_result=payload.get("completeness_result"),
            translation_notes=payload.get("translation_notes", ""),
        ),
        tools=["insight_reporter_tool"],
    )
    register_agent(
        "rag_indexing",
        "Indexes invoice text into the vector store.",
        lambda payload: rag_indexing.run(
            payload["text"],
            payload["doc_id"],
            payload.get("metadata"),
        ),
        tools=["vector_indexer_tool"],
    )
    register_agent(
        "rag_retrieval",
        "Retrieves candidate chunks for a RAG query.",
        lambda payload: rag_retrieval.run(
            payload["query"],
            top_k=payload.get("top_k", 10),
        ),
        tools=["semantic_retriever_tool"],
    )
    register_agent(
        "rag_augmentation",
        "Re-ranks retrieved chunks for response generation.",
        lambda payload: rag_augmentation.run(
            payload["query"],
            payload.get("chunks", []),
            top_k=payload.get("top_k", 5),
        ),
        tools=["chunk_ranker_tool"],
    )
    register_agent(
        "rag_generation",
        "Synthesizes a grounded answer from ranked chunks.",
        lambda payload: rag_generation.run(
            payload["query"],
            payload.get("chunks", []),
        ),
        tools=["response_synthesizer_tool"],
    )
    register_agent(
        "rag_reflection",
        "Evaluates the quality and groundedness of a generated answer.",
        lambda payload: rag_reflection.run(
            payload["query"],
            payload.get("context", ""),
            payload.get("answer", ""),
        ),
        tools=["rag_evaluator_tool"],
    )
    _AGENTS_BOOTSTRAPPED = True


def list_agents() -> list[AgentCard]:
    _bootstrap_agents()
    return [spec.card for spec in _AGENT_REGISTRY.values()]


def send_request(
    recipient: str,
    payload: dict[str, Any] | None = None,
    *,
    sender: str = "system",
    action: str = "run",
    metadata: dict[str, Any] | None = None,
) -> AgentResponse:
    _bootstrap_agents()
    spec = _AGENT_REGISTRY.get(recipient)
    if spec is None:
        available = ", ".join(sorted(_AGENT_REGISTRY))
        raise KeyError(f"Unknown A2A agent '{recipient}'. Available agents: {available}")

    request = AgentRequest(
        sender=sender,
        recipient=recipient,
        action=action,
        payload=payload or {},
        metadata=metadata or {},
    )
    safe_payload = guard_payload(
        request.payload,
        context=f"a2a:{sender}->{recipient}:input",
        direction="input",
        enforce=True,
    )

    with observe(
        f"a2a.{sender}.{recipient}",
        kind="agent",
        input=request.model_dump(),
        metadata={"sender": sender, "recipient": recipient, "action": action},
    ) as span:
        try:
            result = spec.handler(safe_payload)
        except Exception as exc:
            response = AgentResponse(
                request_id=request.request_id,
                sender=recipient,
                recipient=sender,
                status="error",
                error=str(exc),
                metadata={"framework": spec.card.framework, "tools": spec.card.tools},
            )
            span.record_output(response.model_dump())
            span.record_status(str(exc), level="ERROR")
            return response

        safe_result = guard_payload(
            result,
            context=f"a2a:{recipient}->{sender}:output",
            direction="output",
            enforce=False,
        )
        response = AgentResponse(
            request_id=request.request_id,
            sender=recipient,
            recipient=sender,
            status="ok",
            payload=safe_result,
            metadata={"framework": spec.card.framework, "tools": spec.card.tools},
        )
        span.record_output(response.model_dump())
        return response


def request_agent(
    recipient: str,
    payload: dict[str, Any] | None = None,
    *,
    sender: str = "system",
    action: str = "run",
    metadata: dict[str, Any] | None = None,
) -> Any:
    response = send_request(
        recipient,
        payload,
        sender=sender,
        action=action,
        metadata=metadata,
    )
    if response.status != "ok":
        raise RuntimeError(response.error or f"A2A call to '{recipient}' failed")
    return response.payload
