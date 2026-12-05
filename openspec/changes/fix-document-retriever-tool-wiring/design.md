# Technical Design: fix-document-retriever-tool-wiring

> Requirement: "Fix DocumentRetriever QueryExpander and HypotheticalAnswerGenerator init wiring and QueryExpander logger"

## 1. Context & Background
`DocumentRetriever.__init__` (`handler/tools/document_retriever.py`) instantiates `QueryExpander` and `HypotheticalAnswerGenerator`, whose constructors were updated without updating `DocumentRetriever`.

## 2. System Architecture & Component Interaction
```mermaid
flowchart LR
  DR["DocumentRetriever.__init__(config)"] -->|"QueryExpander(self.llm, config)"| QE["QueryExpander (self.logger = logger)"]
  DR -->|"HypotheticalAnswerGenerator(config)"| HA["HypotheticalAnswerGenerator (config.get_model('chatllm'))"]
```

## 3. Interface Contracts & Data Models
- `QueryExpander.__init__(self, llm: BaseChatModel, config: Optional[CommonConfig] = None)`
- `HypotheticalAnswerGenerator.__init__(self, config: CommonConfig)`
- `DocumentRetriever.__init__(self, config: CommonConfig, lightrag_pilot: Optional[Any] = None)`

## 4. Security & Governance
- Restores runtime initialization without altering ACL or governance logic.
