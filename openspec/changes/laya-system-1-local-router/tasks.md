# Tasks: laya-system-1-local-router

- [x] 1.1 [TEST] Write tests for AC1 (`LayaSystem1Router`), AC2 (`QueryHandler._route_query` System 1 hit, System 2 fallback, and `trace.v1` attribution), and AC3 (`CommonConfig.get_router_config`) (`tests/handler/test_laya_system1_router.py`).
- [x] 1.2 [IMPL] Resolve `FlagEmbedding`/`transformers`/`laya` dependency conflict in `requirements.txt`, implement in-process `LayaSystem1Router` in `utils/laya_router.py`, and wire `CommonConfig.get_router_config`, `config/app.yaml`, and `QueryHandler._route_query` (`tests/handler/test_laya_system1_router.py`).
