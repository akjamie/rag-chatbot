# Spec: document-retriever-tool-wiring

## Purpose
Fix `DocumentRetriever.__init__` constructor wiring for `QueryExpander` and `HypotheticalAnswerGenerator`, and initialize `self.logger` in `QueryExpander.__init__`.

## ADDED Requirements

### Requirement: DocumentRetriever Tool Initialization Wiring
`DocumentRetriever.__init__` SHALL construct `QueryExpander(self.llm, config)` and `HypotheticalAnswerGenerator(config)`, and `QueryExpander.__init__` SHALL initialize `self.logger = logger`.

#### Scenario: DocumentRetriever initializes QueryExpander and HypotheticalAnswerGenerator without TypeError or AttributeError
- **GIVEN** a `CommonConfig` mock returning a `chatllm` and `vector_store`
- **WHEN** `DocumentRetriever(config)` is constructed and `retriever.query_expander.run("test")` is called
- **THEN** `DocumentRetriever(config)` SHALL succeed without raising `TypeError` or `AttributeError`, `retriever.hypothetical_generator.llm` SHALL be `config.get_model("chatllm")`, and `retriever.query_expander.logger` SHALL be initialized.

**Acceptance criteria**
- [ ] AC1: `DocumentRetriever(config)` constructs `QueryExpander(self.llm, config)` and `HypotheticalAnswerGenerator(config)` without `TypeError`/`AttributeError` and `QueryExpander.run` logs without missing `self.logger` (test: tests/handler/tools/test_document_retriever_tool_wiring.py)

## Test Strategy
- Unit test in `tests/handler/tools/test_document_retriever_tool_wiring.py` constructing `DocumentRetriever(config)` without patching `QueryExpander` or `HypotheticalAnswerGenerator`, verifying `query_expander.run` and `hypothetical_generator.llm`.
