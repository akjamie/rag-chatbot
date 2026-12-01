# Explore: restore-runtime-baseline

## Codebase Grounding (main @ e78728f)
- `handler/generic_query_handler.py`: already switched to `ReActAgent` during dependency upgrade, but lacks `handle_stream(...)` for `/stream`.
- `api/chat_routes.py`: exposes `/completion` and `/stream` (sync `def` calling `query_handler.handle` / missing `handle_stream`); lacks `/api/chat/query` alias expected by `rag-chatbot-ui`.
- `handler/tools/document_retriever.py`: contains duplicate `run` definitions (lines ~87 and ~361) with inconsistent `relevance_threshold` (0.6 vs 0.7), serial multi-query retrieval, and HyDE branch.
- `handler/agent/react_agent.py`: imports `CitationExtractor`, `ResponseCritic`, `SuggestedQuestionsGenerator` and wires them as tools rather than structured post-processing; has memory double-write (`ConversationBufferMemory` + `conversation_helper.add_*`).
- `handler/tools/response_critic.py`: synchronously rewrites answers with 200-char truncation risk (`_enhance_response`).
- `config/common_settings.py`: `generate_citations` config flag mapped incorrectly; HF reranker branch needs CrossEncoder alignment.
