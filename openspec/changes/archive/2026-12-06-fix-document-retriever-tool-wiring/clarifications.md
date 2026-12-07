# Clarifications: fix-document-retriever-tool-wiring

> Requirement: "Fix DocumentRetriever QueryExpander and HypotheticalAnswerGenerator init wiring and QueryExpander logger"
> Mode: no-grill (self-settled)

## Requirement
"Fix DocumentRetriever QueryExpander and HypotheticalAnswerGenerator init wiring and QueryExpander logger"

## Settled decisions
1. **`DocumentRetriever.__init__` Wiring**: Pass `(self.llm, config)` to `QueryExpander(self.llm, config)` and `config` to `HypotheticalAnswerGenerator(config)` in `handler/tools/document_retriever.py`.
2. **`QueryExpander.logger`**: Import `logger` from `utils.logging_util` and set `self.logger = logger` in `QueryExpander.__init__` (`handler/tools/query_expander.py`).
3. **Backward Compatibility**: Make `config: Optional[CommonConfig] = None` optional on `QueryExpander.__init__` if any caller passes only `llm`, while `DocumentRetriever` passes both `(self.llm, config)`.

## Open questions
(none)
