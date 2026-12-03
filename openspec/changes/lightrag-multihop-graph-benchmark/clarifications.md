# Clarifications: lightrag-multihop-graph-benchmark

> Requirement: "Phase 4: LightRAG dual-level retrieval pilot and multi-hop golden-set benchmark proving GraphRAG beats vector-only"
> Mode: no-grill (self-settled + Round 1 Spec Review resolutions)

## Requirement
"Phase 4: LightRAG dual-level retrieval pilot and multi-hop golden-set benchmark proving GraphRAG beats vector-only"

## Settled decisions
1. **Dual-Level Graph Retrieval (`LightRAGPilot`)**: Implement `handler/tools/lightrag_pilot.py` providing `local` (entity-neighborhood traversal), `global` (theme/community keyword-keyed matching), and `dual` (RRF `k=60`, equal weight `1.0` fusion) retrieval modes. When `relations=None` is passed to `index_documents`, deterministic extraction derives entity tokens from `metadata.get("entities")`, capitalized multi-word spans, and within-chunk co-occurrence edges; explicit `(src, rel, dst)` tuples are added directly. Zero mandatory external API calls.
2. **Strict Fail-Closed Governance & ACL Filtering**: Mirroring `build_qdrant_acl_filter` in `handler/tools/document_retriever.py`, `LightRAGPilot.retrieve` MUST unconditionally require `metadata.get("status") == "INDEXED"` (documents missing `status` or having `QUARANTINED`/`ARCHIVED` are denied). For ACLs: documents missing `acl_groups` or with empty `acl_groups` are denied unless `acl_groups` contains `"public"`; when `user_context` is `None`, `{}`, or has empty `acl_groups`, only `"public"` documents are permitted; when `user_context["acl_groups"]` is non-empty, `"public"` or intersecting groups are permitted.
3. **Backward-Compatible `DocumentRetriever.search_graph` Integration**: Extend `DocumentRetriever.search_graph(query, max_documents=5, mode="legacy", user_context=None)` with default `mode="legacy"` (when `lightrag_pilot` is not attached or `mode="legacy"`, preserves exact existing `graph_store_helper.find_related_chunks` behavior). When `mode in {"dual", "local", "global"}` and `lightrag_pilot` is attached, fuse `graph_store_helper` (reused from `self`, never instantiated per call) and `LightRAGPilot` using RRF (`k=60`, equal weights `1.0`) and stable deduplication key `metadata.get("doc_id") or metadata.get("source") or sha256(page_content)`. If `lightrag_pilot is None`, fall back to `graph_store_helper`; if both are `None`, return `[]`.
4. **Multi-Hop Golden Set & Benchmark Reproducibility**: `eval/multihop_golden_set.json` follows the `eval/golden_set.json` schema (`id`, `category`, `tier`, `complexity`, `query`, `expected_doc_ids`, `hops`) plus a committed `corpus` and `relations` fixture so `eval/graph_vs_vector_benchmark.py` runs deterministically offline comparing `vector_only` vs `graph_hybrid` (`Recall@k`, `MRR`, `k=60`).
5. **Governance Level**: L2 (spec-first) is retained because the change modifies `handler/tools/document_retriever.py` (core retrieval hub).

## Open questions
(none)
