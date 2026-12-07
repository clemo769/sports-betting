# Implementation execution checklist

- [x] Inspect Git HEAD/status and preserve pre-existing changes; Workflow A is committed separately and B-D work remains uncommitted until validation is complete.
- [x] Pre-B-D regression baseline: `pytest -q --basetemp=.pytest_tmp\lifecycle-baseline` -> 391 passed.
- [x] Confirm core DB entities, as-of selector, fixture/OpenFootball capture, market identity, training lineage, prediction persistence, result finality, and read-only API already exist.
- [x] Add source registry, due/manual capture orchestration, append-only capture-run evidence, and CLI entry points. Focused registry tests: 9 passed.
- [x] Persist captured evidence and source rows through the existing DB ingestion boundary; TEST_DATABASE_URL-only end-to-end capture integration passed (1 test); actual source availability remains unknown where providers do not prove it.
- [x] Reconcile seven required and two exploratory market contracts with dataset identities, class order, and settlement including Asian Handicap pushes. Focused compatibility suite: 87 passed.
- [x] Add market-general strict training/registration orchestration while retaining per-market isolation and strict eligibility. Binary and 1X2 multiclass training are covered; model registration binds market key and class order.
- [x] Add independent upcoming-fixture prediction orchestration using active strict models; record per-market unavailable outcomes. Guarded PostgreSQL test confirms seven independent unavailable attempts and cancelled-fixture exclusion.
- [x] Add versioned qualification/abstention decisions and default `both` output. Missing predictions are recorded as unavailable rather than unqualified.
- [x] Add append-only settlement revisions, persisted strict online evaluation, training-baseline comparison, paired event-group bootstrap, and linked promotion decisions. Guarded PostgreSQL test verifies final settlement, correction revision, latest-revision evaluation, and persisted `insufficient_data` status for a one-example fixture.
- [x] Add usable CLI/API service entry points for source capture, upcoming predictions, settlement, and evaluation without moving domain logic into routes.
- [x] Workflow A: capture -> manifest/hash verification -> registry/source persistence -> cross-source linking -> strict as-of features -> FeatureSet persistence/retrieval. `test_workflow_a_capture_link_strict_asof_and_feature_persistence` uses explicit controlled test feeds; unknown, post-cutoff and synthetic evidence are excluded, and no external-provider provenance is claimed.
- [x] Add read-only upcoming prediction API delivery with explicit `both` output, qualification status, strongest qualified market, coverage, abstention and lineage hashes.
- [ ] Workflow B production eligibility: no genuine strict training rows are established; synthetic evidence is rejected and no model may be activated until real per-market training and test evidence passes.
- [x] PostgreSQL integration tests use only `TEST_DATABASE_URL`, verify `sports_predictions_test`, localhost:5432, PostgreSQL 18 and migration head `0011_prediction_evaluation` before writes, and clean their exact inserted rows. Never use `DATABASE_URL` for tests.
- [x] Run full regression: `.venv\\Scripts\\python.exe -m pytest -q --basetemp=.pytest_tmp\\workflow-bcd-full-suite` -> 445 passed, 0 failed; 1,210 existing NumPy/joblib deprecation warnings.
- [x] Focused lifecycle, training, API and qualification tests: 61 passed; promotion and CLI help checks passed.
- [x] Verify test-database row counts are zero after cleanup; `git diff --check` passes (one existing LF-to-CRLF warning). Leave B-D changes uncommitted unless explicitly requested.

Existing worktree changes are not to be discarded. Historical source availability
remains unproven for historical source archives; system first-observed capture time
supports later prospective cutoffs but does not establish provider publication.
Synthetic evidence is explicitly marked and rejected for production model
promotion. Do not write to production or development databases. Migration
`0011_prediction_evaluation` is additive and has only been applied to the
isolated test database.
