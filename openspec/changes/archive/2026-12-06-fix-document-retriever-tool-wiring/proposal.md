# Proposal: fix-document-retriever-tool-wiring

## Why
Live E2E testing of `POST /chat/completion` uncovered `TypeError: QueryExpander.__init__() missing 1 required positional argument: 'config'` in `DocumentRetriever.__init__` (`handler/tools/document_retriever.py:52`). Inspection also revealed `HypotheticalAnswerGenerator(self.llm)` was passed `llm` instead of `config`, and `QueryExpander.__init__` never initializes `self.logger`.

## What Changes
- **`handler/tools/document_retriever.py`**: Update `QueryExpander(self.llm, config)` and `HypotheticalAnswerGenerator(config)` in `DocumentRetriever.__init__`.
- **`handler/tools/query_expander.py`**: Initialize `self.logger = logger` in `QueryExpander.__init__` and default `config: Optional[CommonConfig] = None`.
- **`tests/handler/tools/test_document_retriever_tool_wiring.py`**: Unit tests verifying real `DocumentRetriever.__init__` tool wiring and `QueryExpander.run` logger initialization.

## Impact
- Unblocks live `QueryHandler` / `DocumentRetriever` instantiation during `/chat/completion`.
