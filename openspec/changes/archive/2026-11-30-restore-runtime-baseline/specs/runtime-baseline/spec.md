# Capability: Runtime Baseline & Recovery

## Purpose
Restore a bootable, testable, and contract-compatible query runtime for the RAG chatbot backend after the half-migration state, by wiring the ReActAgent into the QueryHandler and eliminating undefined/duplicate code paths.

## ADDED Requirements

### Requirement: Query Handler Must Execute Without Broken Imports
The query handler SHALL not import modules that no longer exist, SHALL wire the `ReActAgent` for the core query path, and SHALL return a structured `QueryResponse` containing `answer`, `citations`, `suggested_questions`, and `metadata`.

#### Scenario: Execute a domain query through ReActAgent
- **GIVEN** a domain user query and an initialized `ReActAgent`
- **WHEN** the generic query handler processes the query
- **THEN** it invokes the agent, obtains a final answer, attaches citations and suggested questions, and returns a structured response.

**Acceptance criteria**
- [ ] AC1: `handler/generic_query_handler.py` no longer imports `query_process_workflow` and executes the ReAct path (test: tests/handler/test_generic_query_handler.py)

### Requirement: Retrieval and Retrieval Components Must Be Executable
The document retriever SHALL have a single unified `run` implementation, SHALL use consistent thresholds, and SHALL NOT reference undefined attributes such as `hypothetical_generator`.

#### Scenario: Execute retrieval with hybrid behavior
- **GIVEN** a query and a single retriever implementation
- **WHEN** retrieval runs
- **THEN** it returns relevant documents using the configured thresholds without errors.

**Acceptance criteria**
- [ ] AC2: Only one retriever `run` implementation exists with consistent `top_k`/`relevance_threshold` (test: tests/handler/test_generic_query_handler.py)

### Requirement: Streaming Query Completion Must Be Available
The chat API SHALL expose a query endpoint and streaming capability that return responses consistent with the `QueryResponse` contract and do not fail due to missing handlers.

#### Scenario: Stream a query completion
- **GIVEN** a query completion request
- **WHEN** the stream endpoint is invoked
- **THEN** the response streams answer, citations, and suggested questions, and completes without errors.

**Acceptance criteria**
- [ ] AC3: `/api/chat/query` (or equivalent) and `/stream` are implemented/aliased and return structured data (test: tests/handler/test_generic_query_handler.py)

## Constraints & NFRs
- Cold startup time SHALL NOT exceed 10 seconds.
- Simple-query LLM call count SHALL be ≤ 2.
- P95 end-to-end latency target SHALL be ≤ 3 seconds.

## Out of Scope
- UI frontend changes beyond API contract alignment.
- Migrating vector database or graph database architecture.

## Test Strategy
Automated unit/integration testing via pytest, including deprecation-error mode and startup latency tests.
