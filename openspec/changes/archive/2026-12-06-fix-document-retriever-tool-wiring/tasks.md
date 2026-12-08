# Tasks: fix-document-retriever-tool-wiring

- [x] 1.1 Write `tests/handler/tools/test_document_retriever_tool_wiring.py` (RED) and fix `handler/tools/document_retriever.py` + `handler/tools/query_expander.py` (GREEN). (test: tests/handler/tools/test_document_retriever_tool_wiring.py) Verified: `.\venv\Scripts\python.exe -m pytest tests/handler/tools/test_document_retriever_tool_wiring.py -v` -> `1 passed, 2 warnings in 1.02s`; full `.\venv\Scripts\python.exe -m pytest tests -v --tb=short` -> `49 passed, 6 warnings in 12.60s`.
