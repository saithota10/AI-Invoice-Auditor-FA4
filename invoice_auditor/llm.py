import json
import os

import litellm

from invoice_auditor.config import (
    LLM_MODEL,
    VISION_MODEL,
)
from invoice_auditor.guardrails import enforce_input, enforce_output
from invoice_auditor.observability import observe

litellm.drop_params = True

TEXT_ONLY_MODELS_FOR_VISION = ("cohere.command-r-plus", "cohere.command-r-v1")


def llm_enabled(model: str = LLM_MODEL) -> bool:
    normalized = model.lower()

    if normalized.startswith("bedrock/"):
        return bool(
            (os.getenv("AWS_ACCESS_KEY_ID") and os.getenv("AWS_SECRET_ACCESS_KEY"))
            or os.getenv("AWS_PROFILE")
        )
    if normalized.startswith(("gpt", "openai/")):
        return bool(os.getenv("OPENAI_API_KEY"))
    if normalized.startswith(("anthropic/", "claude")):
        return bool(os.getenv("ANTHROPIC_API_KEY"))
    if normalized.startswith(("gemini", "google/")):
        return bool(os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY"))
    if normalized.startswith("ollama/"):
        return True

    return any(
        os.getenv(key)
        for key in (
            "OPENAI_API_KEY",
            "ANTHROPIC_API_KEY",
            "GEMINI_API_KEY",
            "GOOGLE_API_KEY",
            "AWS_PROFILE",
        )
    )


def _scan_input(text: str) -> str:
    return enforce_input(text, context="llm.prompt")


def _scan_output(prompt: str, output: str) -> str:
    return enforce_output(prompt, output, context="llm.output")


def llm_complete(
    prompt: str,
    system: str = "",
    model: str = LLM_MODEL,
    temperature: float = 0.1,
    trace_name: str = "",
) -> str:
    prompt = _scan_input(prompt)
    system = _scan_input(system) if system else ""

    messages: list[dict[str, str]] = []
    if system:
        messages.append({"role": "system", "content": system})
    messages.append({"role": "user", "content": prompt})

    observation_name = trace_name or "llm.complete"
    with observe(
        observation_name,
        kind="generation",
        input=messages,
        metadata={"temperature": temperature},
        model=model,
        model_parameters={"temperature": temperature},
    ) as generation:
        response = litellm.completion(  # pyrefly: ignore[not-callable]
            model=model,
            messages=messages,
            temperature=temperature,
        )
        content = _scan_output(prompt, response.choices[0].message.content or "")
        generation.record_output(content)
        usage = getattr(response, "usage", None)
        if usage is not None:
            generation.record_usage(usage)
        return content


def llm_complete_json(
    prompt: str,
    system: str = "",
    model: str = LLM_MODEL,
    trace_name: str = "",
) -> dict:
    system_with_json = (system + "\n" if system else "") + "Respond with valid JSON only."
    raw = llm_complete(prompt, system=system_with_json, model=model, trace_name=trace_name)
    cleaned = raw.strip()
    if cleaned.startswith("```"):
        cleaned = cleaned.split("\n", 1)[-1]
        if cleaned.endswith("```"):
            cleaned = cleaned[: -len("```")]
    if "{" in cleaned and "}" in cleaned:
        cleaned = cleaned[cleaned.find("{") : cleaned.rfind("}") + 1]
    return json.loads(cleaned)


def llm_vision(
    image_path: str,
    prompt: str,
    model: str = VISION_MODEL,
    trace_name: str = "",
) -> str:
    import base64

    prompt = _scan_input(prompt)
    selected_model = model
    normalized_model = model.lower()
    if any(text_only_model in normalized_model for text_only_model in TEXT_ONLY_MODELS_FOR_VISION):
        selected_model = LLM_MODEL

    with open(image_path, "rb") as f:
        b64 = base64.b64encode(f.read()).decode()

    ext = image_path.rsplit(".", 1)[-1].lower()
    mime = {"png": "image/png", "jpg": "image/jpeg", "jpeg": "image/jpeg"}.get(ext, "image/png")

    messages = [
        {
            "role": "user",
            "content": [
                {"type": "text", "text": prompt},
                {"type": "image_url", "image_url": {"url": f"data:{mime};base64,{b64}"}},
            ],
        }
    ]

    observation_name = trace_name or "llm.vision"
    with observe(
        observation_name,
        kind="generation",
        input={"prompt": prompt, "image_path": image_path},
        metadata={"mode": "vision"},
        model=selected_model,
        model_parameters={"temperature": 0.1},
    ) as generation:
        response = litellm.completion(  # pyrefly: ignore[not-callable]
            model=selected_model,
            messages=messages,
            temperature=0.1,
        )
        content = _scan_output(prompt, response.choices[0].message.content or "")
        generation.record_output(content)
        usage = getattr(response, "usage", None)
        if usage is not None:
            generation.record_usage(usage)
        return content
