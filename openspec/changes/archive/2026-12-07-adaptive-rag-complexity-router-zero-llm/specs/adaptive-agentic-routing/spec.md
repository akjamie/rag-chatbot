# Delta Spec: Adaptive Agentic Routing & ACL Pre-Filtering

## Purpose
Add Adaptive-RAG complexity routing (`direct` / `fast` / `agentic`), zero-LLM CRAG retrieval evaluation, a bounded multi-hop loop (`max_hops <= 4`) with on-demand `search_graph`, and Qdrant ACL/Tier/Sensitivity/Status pre-filtering.

## ADDED Requirements

### Requirement: Adaptive-RAG Complexity Routing
`LangGraphRAGAgent` SHALL route queries into `direct`, `fast`, or `agentic` via `classify_query_route`, skipping retrieval for `direct` queries.

#### Scenario: Direct greeting skips retrieval
- **GIVEN** a conversational greeting such as `"Hello, how are you?"`
- **WHEN** `LangGraphRAGAgent.process_query` executes
- **THEN** `trace_summary.route == "direct"` and `DocumentRetriever.run` is not called

**Acceptance criteria**
- [ ] AC1: `classify_query_route` routes greetings to `direct`, standard lookups to `fast`, and multi-hop queries to `agentic`, and `direct` skips retrieval (test: tests/handler/test_adaptive_agentic_routing.py)

### Requirement: Zero-LLM CRAG Evaluator and Bounded Multi-Hop Loop
`LangGraphRAGAgent` SHALL evaluate retrieval quality without extra LLM calls (`correct` / `ambiguous` / `incorrect`) and bound multi-hop retries to `max_hops <= 4`.

#### Scenario: Incorrect retrieval triggers bounded retry up to max_hops
- **GIVEN** an `agentic` query with `max_hops=2` where initial retrieval scores below `0.4` (`incorrect`) and retry succeeds (`>= 0.7`)
- **WHEN** `LangGraphRAGAgent.process_query` executes
- **THEN** the graph retries retrieval without exceeding `max_hops <= 4` and records `hop_count` in `trace_summary`

**Acceptance criteria**
- [ ] AC2: Zero-LLM CRAG classifies retrieval into `correct`/`ambiguous`/`incorrect` and bounds multi-hop retries to `max_hops <= 4` (test: tests/handler/test_adaptive_agentic_routing.py)

### Requirement: On-Demand Graph Search and ACL Pre-Filtering
`DocumentRetriever` SHALL construct Qdrant `Filter` conditions for `acl_groups`, `tier`, `sensitivity`, and `status == "INDEXED"` before vector search, and expose `search_graph` for on-demand multi-hop queries.

#### Scenario: Qdrant query includes ACL and status pre-filters
- **GIVEN** `DocumentRetriever` with `hybrid_enabled=True` and `user_context={"acl_groups": ["eng"], "allowed_sensitivities": ["public", "internal"]}`
- **WHEN** `DocumentRetriever.run(query="architecture", user_context=...)` is called
- **THEN** `client.query_points` receives a `query_filter` enforcing `metadata.acl_groups`, `metadata.sensitivity`, and `metadata.status == "INDEXED"`

**Acceptance criteria**
- [ ] AC3: `build_qdrant_acl_filter` and `DocumentRetriever` pass ACL/sensitivity/status pre-filters into Qdrant `query_points`, and `search_graph` is available on-demand (test: tests/handler/test_adaptive_agentic_routing.py)

## Test Strategy
Unit tests in `tests/handler/test_adaptive_agentic_routing.py` will verify:
1. `classify_query_route` (`direct` / `fast` / `agentic`) and `direct` skipping retrieval.
2. Zero-LLM CRAG verdict thresholds and `max_hops <= 4` loop termination.
3. `build_qdrant_acl_filter` and `DocumentRetriever` passing `query_filter` to Qdrant `query_points`.
4. On-demand `search_graph` invocation during `agentic` multi-hop execution.
