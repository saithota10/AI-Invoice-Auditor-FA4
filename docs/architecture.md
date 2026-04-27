# AI Invoice Auditor Architecture

This document explains how the project works end to end and how the main runtime layers fit together:

- `Streamlit` for the operator UI
- `LangGraph` for workflow orchestration
- `A2A` for typed agent-to-agent routing
- `MCP` for tool discovery and invocation
- `LLM Guard` for safety checks at the boundaries
- `LangFuse` for observability across workflows, agents, tools, guardrails, and LLM calls

## PNG Overview

![Architecture Overview](architecture_overview.png)

## 1. System Overview

```mermaid
flowchart TB
    user[Support Agent / Reviewer]

    subgraph entrypoints[Entrypoints]
        ui[Streamlit UI<br/>invoice_auditor/app.py]
        cli[CLI Runner<br/>main.py / run_invoice_auditor.sh]
        mcpServer[FastMCP Server<br/>invoice_auditor/mcp_server.py]
    end

    subgraph workflows[LangGraph Workflows]
        auditGraph[Invoice Audit Graph<br/>invoice_auditor/orchestrator.py]
        ragGraph[RAG Q&A Graph<br/>invoice_auditor/rag_pipeline.py]
    end

    subgraph runtime[Runtime Coordination Layer]
        a2a[A2A Router<br/>invoice_auditor/a2a.py]
        mcpClient[MCP Tool Registry + Client<br/>invoice_auditor/mcp_client.py]
        guardrails[LLM Guard Boundary Enforcement<br/>invoice_auditor/guardrails.py]
        observability[LangFuse Observability<br/>invoice_auditor/observability.py]
    end

    subgraph agents[Agent Wrappers]
        monitorAgent[invoice_monitor]
        extractorAgent[extractor]
        translationAgent[translation]
        dataValidationAgent[data_validation]
        businessValidationAgent[business_validation]
        reportingAgent[reporting]
        ragIndexAgent[rag_indexing]
        ragRetrieveAgent[rag_retrieval]
        ragAugmentAgent[rag_augmentation]
        ragGenerateAgent[rag_generation]
        ragReflectAgent[rag_reflection]
    end

    subgraph tools[Tool Implementations]
        watcherTool[invoice_watcher]
        harvesterTool[data_harvester]
        bridgeTool[lang_bridge]
        completenessTool[data_completeness_checker]
        erpTool[business_validator]
        reportTool[insight_reporter]
        vectorTool[vector_indexer]
        searchTool[semantic_retriever]
        rerankTool[chunk_ranker]
        synthTool[response_synthesizer]
        evalTool[rag_evaluator]
        llmLayer[LLM + Embedding Layer<br/>invoice_auditor/llm.py<br/>embedding_provider.py]
    end

    subgraph storage[Data + Persistence]
        incoming[data/incoming]
        fixtures[data/invoices]
        erp[(ERP Mock Data<br/>data/ERP_mockdata)]
        rules[(Validation Rules<br/>data/validation_rules.json)]
        reports[(Report Assets + Review JSON<br/>reports/)]
        vectors[(FAISS Vector Store<br/>vector_store/)]
    end

    user --> ui
    user --> cli

    cli --> auditGraph
    cli --> ragGraph
    ui --> auditGraph
    ui --> ragGraph
    ui --> mcpClient
    mcpServer --> mcpClient

    auditGraph --> a2a
    ragGraph --> a2a

    a2a --> monitorAgent
    a2a --> extractorAgent
    a2a --> translationAgent
    a2a --> dataValidationAgent
    a2a --> businessValidationAgent
    a2a --> reportingAgent
    a2a --> ragIndexAgent
    a2a --> ragRetrieveAgent
    a2a --> ragAugmentAgent
    a2a --> ragGenerateAgent
    a2a --> ragReflectAgent

    monitorAgent --> mcpClient
    extractorAgent --> mcpClient
    translationAgent --> mcpClient
    dataValidationAgent --> mcpClient
    businessValidationAgent --> mcpClient
    reportingAgent --> mcpClient
    ragIndexAgent --> mcpClient
    ragRetrieveAgent --> mcpClient
    ragAugmentAgent --> mcpClient
    ragGenerateAgent --> mcpClient
    ragReflectAgent --> mcpClient

    mcpClient --> watcherTool
    mcpClient --> harvesterTool
    mcpClient --> bridgeTool
    mcpClient --> completenessTool
    mcpClient --> erpTool
    mcpClient --> reportTool
    mcpClient --> vectorTool
    mcpClient --> searchTool
    mcpClient --> rerankTool
    mcpClient --> synthTool
    mcpClient --> evalTool

    watcherTool --> incoming
    watcherTool -. sample fixtures .-> fixtures
    harvesterTool --> incoming
    harvesterTool -. fixture parsing .-> fixtures
    completenessTool --> rules
    erpTool --> erp
    reportTool --> reports
    vectorTool --> vectors
    searchTool --> vectors

    harvesterTool --> llmLayer
    bridgeTool --> llmLayer
    rerankTool --> llmLayer
    synthTool --> llmLayer
    evalTool --> llmLayer
    vectorTool --> llmLayer
    searchTool --> llmLayer

    guardrails -. protect .-> a2a
    guardrails -. protect .-> mcpClient
    guardrails -. protect .-> llmLayer

    observability -. trace .-> auditGraph
    observability -. trace .-> ragGraph
    observability -. trace .-> a2a
    observability -. trace .-> mcpClient
    observability -. trace .-> guardrails
    observability -. trace .-> llmLayer
```

## 2. Invoice Audit Workflow

This is the operational workflow used when an invoice is uploaded through the UI or when the audit pipeline is triggered from the CLI.

```mermaid
flowchart LR
    start([Start Audit Run])
    monitor[LangGraph: monitor node]
    extract[LangGraph: extract node]
    translate[LangGraph: translate node]
    validateData[LangGraph: validate_data node]
    validateBusiness[LangGraph: validate node]
    report[LangGraph: report node]
    index[Index invoice text into FAISS]
    advance{More invoices?}
    endNode([Done])

    start --> monitor --> extract --> translate --> validateData --> validateBusiness --> report --> index --> advance
    advance -- Yes --> extract
    advance -- No --> endNode
```

### Audit workflow internals

```mermaid
sequenceDiagram
    autonumber
    participant User as User / UI
    participant Streamlit as Streamlit UI
    participant LangGraph as Audit LangGraph
    participant A2A as A2A Router
    participant MCP as MCP Client
    participant Tools as Audit Tools
    participant Stores as Files / ERP / Reports / Vector Store
    participant Guard as LLM Guard
    participant Trace as LangFuse

    User->>Streamlit: Upload invoice + meta or click Run Audit
    Streamlit->>LangGraph: run_pipeline()
    Trace-->>LangGraph: start workflow trace

    LangGraph->>A2A: request_agent(invoice_monitor)
    Guard-->>A2A: validate inbound payload
    Trace-->>A2A: span(agent request)
    A2A->>MCP: invoke_tool(invoice_watcher_tool)
    Guard-->>MCP: validate tool input
    MCP->>Tools: watch_invoices()
    Tools->>Stores: read data/incoming/*.meta.json + attachments
    Stores-->>Tools: invoice package list
    Tools-->>MCP: discovered invoices
    MCP-->>A2A: tool result
    A2A-->>LangGraph: invoice list

    loop Per invoice
        LangGraph->>A2A: request_agent(extractor)
        A2A->>MCP: invoke_tool(data_harvester_tool)
        MCP->>Tools: harvest_data(file)
        Tools->>Stores: read PDF/DOCX/image
        Tools->>Guard: scan LLM input/output if LLM path is used
        Tools-->>MCP: structured invoice data
        MCP-->>A2A: extraction result
        A2A-->>LangGraph: extracted payload

        LangGraph->>A2A: request_agent(translation)
        A2A->>MCP: invoke_tool(lang_bridge_tool)
        MCP->>Tools: translate_text(...)
        Tools-->>MCP: translated fields + confidence
        MCP-->>A2A: translation result
        A2A-->>LangGraph: translated invoice

        LangGraph->>A2A: request_agent(data_validation)
        A2A->>MCP: invoke_tool(data_completeness_checker_tool)
        MCP->>Tools: check_completeness(...)
        Tools->>Stores: read validation_rules.json
        Tools-->>MCP: completeness result
        MCP-->>A2A: completeness result
        A2A-->>LangGraph: completeness result

        LangGraph->>A2A: request_agent(business_validation)
        A2A->>MCP: invoke_tool(business_validation_tool)
        MCP->>Tools: validate_against_erp(...)
        Tools->>Stores: read ERP mock data
        Tools-->>MCP: discrepancy result
        MCP-->>A2A: ERP validation result
        A2A-->>LangGraph: final validation result

        LangGraph->>A2A: request_agent(reporting)
        A2A->>MCP: invoke_tool(insight_reporter_tool)
        MCP->>Tools: generate_report(...)
        Tools->>Stores: write markdown/json/html/csv/pdf
        Tools->>MCP: index report summary into vector store
        MCP-->>A2A: report metadata
        A2A-->>LangGraph: report result

        LangGraph->>A2A: request_agent(rag_indexing)
        A2A->>MCP: invoke_tool(vector_indexer_tool)
        MCP->>Tools: index_document(raw_text)
        Tools->>Stores: write FAISS vectors + metadata
        Tools-->>MCP: indexing result
        MCP-->>A2A: indexing result
        A2A-->>LangGraph: indexing result
    end

    LangGraph-->>Streamlit: reports + status + errors
    Streamlit-->>User: show approval / review / rejection state
```

## 3. Human Review + Manual Decision Path

This is the path that matters when the automated workflow does not approve an invoice and a human reviewer overrides or confirms the result.

```mermaid
sequenceDiagram
    autonumber
    participant Reviewer as Human Reviewer
    participant UI as Streamlit Review Tab
    participant MCP as MCP Client
    participant Reporter as insight_reporter.record_review_feedback
    participant Reports as reports/*.json
    participant Vector as FAISS Index

    Reviewer->>UI: Open report and submit decision + reason
    UI->>MCP: invoke_tool(review_feedback_tool)
    MCP->>Reporter: record_review_feedback(report_json_path, decision, reviewer, notes)
    Reporter->>Reports: update review_history, human_decision, status
    Reporter->>Vector: index review summary as manual_review knowledge
    Reporter-->>MCP: updated report payload
    MCP-->>UI: updated report payload
    UI-->>Reviewer: show current status and review history
```

### What gets indexed from manual review

- invoice number
- invoice file
- current report status
- automated recommendation
- manual human decision
- reviewer name
- reviewer notes
- review timestamp
- discrepancies and warnings

That is why the Q&A layer can now answer questions like:

- `Was INV-1001 approved manually?`
- `Why was INV-1001 approved manually?`
- `What note did the reviewer leave on INV-1001?`

## 4. RAG Q&A Workflow

```mermaid
flowchart LR
    ask([User Question]) --> retrieve[LangGraph: retrieve]
    retrieve --> augment[LangGraph: augment]
    augment --> generate[LangGraph: generate]
    generate --> reflect[LangGraph: reflect]
    reflect --> answer([Answer + Relevance Scores])
```

### RAG sequence

```mermaid
sequenceDiagram
    autonumber
    participant User as User
    participant UI as Streamlit Q&A Tab / CLI
    participant RAG as RAG LangGraph
    participant A2A as A2A Router
    participant MCP as MCP Client
    participant Tools as RAG Tools
    participant Vector as FAISS Vector Store
    participant Guard as LLM Guard
    participant Trace as LangFuse

    User->>UI: Ask question about invoice/report
    UI->>RAG: ask_question(query)
    Trace-->>RAG: start rag pipeline trace

    RAG->>A2A: request_agent(rag_retrieval)
    A2A->>MCP: invoke_tool(semantic_retriever_tool)
    MCP->>Tools: semantic_search(query)
    Tools->>Vector: retrieve top-k chunks
    Vector-->>Tools: candidate chunks
    Tools-->>MCP: retrieved chunks
    MCP-->>A2A: retrieved chunks
    A2A-->>RAG: raw chunks

    RAG->>A2A: request_agent(rag_augmentation)
    A2A->>MCP: invoke_tool(chunk_ranker_tool)
    MCP->>Tools: rerank_chunks(query, chunks)
    Tools->>Guard: scan prompt/output if LLM reranker path is used
    Tools-->>MCP: ranked chunks
    MCP-->>A2A: ranked chunks
    A2A-->>RAG: ranked chunks

    RAG->>A2A: request_agent(rag_generation)
    A2A->>MCP: invoke_tool(response_synthesizer_tool)
    MCP->>Tools: synthesize_response(query, ranked_chunks)
    Tools->>Guard: scan generation prompt + output
    Tools-->>MCP: answer
    MCP-->>A2A: answer
    A2A-->>RAG: answer

    RAG->>A2A: request_agent(rag_reflection)
    A2A->>MCP: invoke_tool(rag_evaluator_tool)
    MCP->>Tools: evaluate_response(query, context, answer)
    Tools-->>MCP: relevance / groundedness scores
    MCP-->>A2A: evaluation result
    A2A-->>RAG: evaluation result

    RAG-->>UI: answer + scores + source chunks
    UI-->>User: display response
```

## 5. Cross-Cutting Architecture

These two subsystems are not the business workflow themselves, but they are applied everywhere important.

### 5.1 LLM Guard placement

```mermaid
flowchart TB
    in[User / Agent / Tool Payload]
    a2a[A2A Boundary]
    mcp[MCP Tool Boundary]
    llm[LLM Prompt / Response]
    out[Downstream Consumer]

    in --> a2a --> mcp --> llm --> out

    guard1[guard_payload / enforce_input]
    guard2[guard_payload / enforce_input]
    guard3[enforce_input / enforce_output]

    guard1 -. validates .-> a2a
    guard2 -. validates .-> mcp
    guard3 -. validates .-> llm
```

### 5.2 LangFuse placement

```mermaid
flowchart TB
    workflow[LangGraph Workflow Span]
    agent[A2A Agent Span]
    tool[MCP Tool Span]
    guard[Guardrail Span]
    generation[LLM Generation Span]

    workflow --> agent --> tool --> generation
    agent --> guard
    tool --> guard
    generation --> guard
```

LangFuse captures:

- workflow-level spans for audit and RAG graphs
- agent-level spans for A2A requests
- tool-level spans for MCP invocations
- guardrail spans for boundary checks
- generation spans for LLM completions and vision calls

## 6. Code-Level Responsibility Map

| Concern | Primary Files |
|---|---|
| UI / operator workflow | `invoice_auditor/app.py` |
| CLI startup | `main.py`, `run_invoice_auditor.sh` |
| Audit workflow graph | `invoice_auditor/orchestrator.py` |
| RAG workflow graph | `invoice_auditor/rag_pipeline.py` |
| A2A routing | `invoice_auditor/a2a.py` |
| MCP registry / invocation | `invoice_auditor/mcp_client.py` |
| External MCP server | `invoice_auditor/mcp_server.py` |
| Guardrails | `invoice_auditor/guardrails.py` |
| LangFuse tracing | `invoice_auditor/observability.py` |
| LLM access | `invoice_auditor/llm.py` |
| Invoice extraction | `invoice_auditor/tools/data_harvester.py` |
| Translation | `invoice_auditor/tools/lang_bridge.py` |
| Completeness checks | `invoice_auditor/tools/data_completeness_checker.py` |
| ERP validation | `invoice_auditor/tools/business_validator.py` |
| Reporting + review persistence | `invoice_auditor/tools/insight_reporter.py` |
| Vector indexing | `invoice_auditor/tools/vector_indexer.py` |
| Retrieval | `invoice_auditor/tools/semantic_retriever.py` |
| Reranking | `invoice_auditor/tools/chunk_ranker.py` |
| Answer generation | `invoice_auditor/tools/response_synthesizer.py` |
| RAG evaluation | `invoice_auditor/tools/rag_evaluator.py` |

## 7. Practical Runtime Summary

The most important architectural rule in the current codebase is:

```text
Streamlit / CLI
  -> LangGraph node
  -> A2A agent request
  -> MCP tool invocation
  -> concrete tool implementation
  -> storage / LLM / vector layer
```

And around that path:

- `LLM Guard` protects the boundaries.
- `LangFuse` traces the boundaries.
- `Reports` persist both automation output and human review state.
- `FAISS` stores both invoice content and report/review knowledge for Q&A.
