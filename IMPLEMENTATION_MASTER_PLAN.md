# Implementation execution checklist

- [x] Inspect Git HEAD/status and preserve pre-existing changes (HEAD 62ac2df; dirty worktree preserved).
- [x] Baseline regression: `pytest -q --basetemp=.pytest_tmp\lifecycle-baseline` -> 391 passed.
- [x] Confirm core DB entities, as-of selector, fixture/OpenFootball capture, market identity, training lineage, prediction persistence, result finality, and read-only API already exist.
- [x] Add source registry, due/manual capture orchestration, append-only capture-run evidence, and CLI entry points. Focused registry tests: 9 passed.
- [x] Persist captured evidence and source rows through the existing DB ingestion boundary; TEST_DATABASE_URL-only end-to-end capture integration passed (1 test); actual source availability remains unknown where providers do not prove it.
- [x] Reconcile seven required and two exploratory market contracts with dataset identities, class order, and settlement including Asian Handicap pushes. Focused compatibility suite: 87 passed.
- [x] Add market-general strict training/registration orchestration while retaining per-market isolation and strict eligibility. Binary and 1X2 multiclass training are covered; model registration binds market key and class order.
- [x] Add independent upcoming-fixture prediction orchestration using active strict models; record per-market unavailable outcomes. DB-backed service and CLI added; no full PostgreSQL prediction run yet.
- [x] Add versioned qualification/abstention decisions and default `both` output. Missing predictions are recorded as unavailable rather than unqualified.
- [x] Add market settlement, evaluation aggregation, and append-only promotion decision evidence around existing DB services. Explicit observation settlement and read-only latest-revision evaluation CLIs added; promotion persistence remains a service API.
- [x] Add usable CLI/API service entry points for source capture, upcoming predictions, settlement, and evaluation without moving domain logic into routes.
- [x] Workflow A: capture -> manifest/hash verification -> registry/source persistence -> cross-source linking -> strict as-of features -> FeatureSet persistence/retrieval. `test_workflow_a_capture_link_strict_asof_and_feature_persistence` uses explicit controlled test feeds; unknown, post-cutoff and synthetic evidence are excluded, and no external-provider provenance is claimed.
- [ ] Workflows B-D: strict model registration/promotion, upcoming seven-market prediction, and prediction-to-final-evaluation still lack complete connected PostgreSQL runs.
- [x] PostgreSQL integration tests used only `TEST_DATABASE_URL`, verified `sports_predictions_test` and migration head `0010_prediction_lifecycle` before writes; final row counts were zero after cleanup. Never use `DATABASE_URL` for tests.
- [x] Run full regression and diagnostics: `.venv\\Scripts\\python.exe -m pytest -q --basetemp=.pytest_tmp\\workflow-a-full-suite` -> 429 passed, 0 failed; 1,210 NumPy/joblib deprecation warnings.

Existing worktree changes are not to be discarded. Historical source availability
remains unproven for historical source archives; system first-observed capture time
supports later prospective cutoffs but does not establish provider publication.
Synthetic evidence is explicitly marked and rejected in strict as-of selection. Do
not write to production or development databases. Any schema additions require
explicit Alembic revisions and isolated test-database validation only.
