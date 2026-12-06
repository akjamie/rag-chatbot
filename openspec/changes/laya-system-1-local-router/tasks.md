# Tasks: laya-system-1-local-router

- [x] 1.1 [TEST] Write failing tests for AC1 (`LayaSystem1Client`), AC2 (`QueryHandler._route_query` System 1 hit, System 2 fallback, and `trace.v1` attribution), and AC3 (`CommonConfig.get_router_config`) (`tests/handler/test_laya_system1_router.py`). (Red: `3 failed`; Green: `3 passed`)
- [x] 1.2 [IMPL] Create `laya_service.py`, `utils/laya_router.py`, and wire `CommonConfig.get_router_config`, `config/app.yaml`, and `QueryHandler._route_query` (`tests/handler/test_laya_system1_router.py`). (Full suite: `80 passed, 6 warnings in 16.55s`)
