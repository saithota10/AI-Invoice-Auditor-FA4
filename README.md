# AI Invoice Auditor

AI Invoice Auditor is a Python 3.11 project for multilingual invoice extraction, translation, validation, reporting, and invoice Q&A. The app includes:

- a LangGraph-based invoice audit pipeline
- a Streamlit UI for audit, review, and support-agent workflows
- FastMCP tool endpoints for the major invoice and RAG tools
- an A2A routing layer between the LangGraph workflows and the individual agents
- enforced guardrails at the LLM, MCP, and A2A boundaries
- LangFuse tracing across workflow nodes, agent calls, tool calls, guardrail checks, and LLM generations
- FAISS-based invoice indexing and retrieval
- offline-first parsing, reporting, and smoke tests so the project can run without an LLM key for core validation flows

## What the project does

The invoice pipeline monitors `data/incoming/` for workflow processing:

1. monitor the invoice folder
2. extract structured invoice data from PDF, DOCX, and image inputs
3. translate non-English invoice fields into English
4. validate completeness against configurable rules in `data/validation_rules.json`
5. compare invoice data against ERP mock data in `data/ERP_mockdata/`
6. generate Markdown, JSON, HTML, CSV, and PDF audit reports
7. index invoice text for invoice Q&A

Sample fixture invoices are still stored under `data/invoices/` for testing and reference. Upload new packages through the UI or place them into `data/incoming/` to trigger the workflow.

The UI includes:

- a dashboard and file queue
- audit execution
- human review actions with persisted review history
- configurable validation rules
- invoice RAG Q&A
- generated report browsing

## Runtime architecture

The execution path is now:

```text
LangGraph workflow
  -> A2A request router
  -> agent wrapper
  -> MCP tool invocation
  -> tool implementation
```

This means the repo uses the runtime layers directly instead of bypassing them with local imports.

- LangGraph drives the invoice and RAG workflows.
- A2A is implemented in `invoice_auditor/a2a.py` with typed request/response envelopes and an agent registry.
- MCP is implemented through `invoice_auditor/mcp_client.py` and exposed externally by `invoice_auditor/mcp_server.py`.
- Guardrails are enforced in `invoice_auditor/guardrails.py`.
- LangFuse tracing is centralized in `invoice_auditor/observability.py`.

For a detailed system diagram, see [`docs/architecture.md`](docs/architecture.md).

## Repository layout

```text
main.py
readme.md
invoice_auditor/
  a2a.py
  app.py
  config.py
  llm.py
  mcp_client.py
  models.py
  observability.py
  prompts.py
  guardrails.py
  orchestrator.py
  rag_pipeline.py
  mcp_server.py
  agents/
  tools/
data/
  invoices/
  ERP_mockdata/
  validation_rules.json
tests/
  test_runtime_layers.py
  test_smoke.py
```

## Requirements

- Python `3.11`
- `uv` package manager
- Tesseract OCR installed on the machine for scanned invoice OCR

On Ubuntu/Debian:

```bash
sudo apt-get update
sudo apt-get install -y tesseract-ocr
```

## Setup

From the project root:

```bash
uv sync
```

This installs the application plus the smoke-test dependency set.

The project reads non-secret runtime settings from a root `.env` file. A starter file is already present at `.env`, and a tracked template is available at `.env.example`.

## Optional environment variables

The project can run its local smoke tests and the core offline parser without an LLM provider. For richer extraction, report generation, and RAG answer generation, set provider credentials in your shell or deployment environment rather than the tracked `.env` template.

Examples:

```bash
# Edit .env for app settings
REASONING_MODEL=bedrock/amazon.nova-lite-v1:0
RAG_MODEL=bedrock/cohere.command-r-plus-v1:0
TRANSLATION_MODEL=helsinki-nlp
EMBEDDING_MODEL=cohere.embed-english-v3

# Optional LangFuse tracing
LANGFUSE_PUBLIC_KEY=...
LANGFUSE_SECRET_KEY=...
LANGFUSE_HOST=https://cloud.langfuse.com
```

Useful config variables:

- `REASONING_MODEL`
- `RAG_MODEL`
- `TRANSLATION_MODEL`
- `EMBEDDING_MODEL`
- `LANGFUSE_PUBLIC_KEY`
- `LANGFUSE_SECRET_KEY`
- `LANGFUSE_HOST`

Credentials such as `OPENAI_API_KEY`, `ANTHROPIC_API_KEY`, `GEMINI_API_KEY`, AWS credentials, and `HF_TOKEN` can still be provided through standard environment variables when needed.

With the Bedrock defaults above, the app uses:

- `amazon.nova-lite-v1:0` for general LLM calls
- `cohere.command-r-plus-v1:0` for RAG generation, reranking, and evaluation
- `cohere.embed-english-v3` for embeddings

Scanned-image extraction uses the reasoning model by default, and local translation uses the Helsinki-NLP MarianMT path.

Validation rules live in `data/validation_rules.json` and can also be updated from the Streamlit UI.

## How to run

### 1. Launch the Streamlit UI

```bash
uv run python main.py ui
```

### 2. Run the invoice audit pipeline from the CLI

```bash
uv run python main.py audit
```

### 3. Index invoices for RAG

```bash
uv run python main.py index
```

### 4. Ask a question against indexed invoices

```bash
uv run python main.py ask "What is the total amount on invoice INV-1002?"
```

### 5. Start the MCP tool server

```bash
uv run python main.py mcp
```

## How to test

Run the smoke test suite:

```bash
uv run python main.py test
```

or directly:

```bash
uv run pytest -q
```

The smoke tests cover:

- invoice discovery
- offline PDF parsing
- ERP discrepancy detection
- report asset generation
- MCP tool discovery and invocation
- A2A agent routing
- guardrail blocking behavior
- LangFuse-safe observation handling

## Recommended verification flow

After `uv sync`, verify the project in this order:

1. `uv run pytest -q`
2. `uv run python main.py audit`
3. `uv run python main.py ui`
4. open the `Review` tab and save a review action
5. `uv run python main.py index`
6. `uv run python main.py ask "Which PO is on INV-1002?"`

## Report outputs

Generated reports are written to `reports/` and include:

- `.md`
- `.json`
- `.html`
- `.csv`
- `.pdf`

## Notes

- Non-English translation uses local MarianMT models and may download the model weights on first use.
- OCR uses Tesseract first and falls back to multimodal LLM extraction when configured.
- If no LLM provider is configured, the project still supports offline extraction, validation, report generation, and smoke testing. RAG answer generation falls back to extractive output.
- If LangFuse credentials are present, traces are emitted for workflows, A2A hops, tools, guardrails, and LLM calls.
