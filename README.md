# Sports Predictions Platform (Prototype)

Repository scaffold for the sports predictions platform prototype.

Quick start

1. Create a Python virtual environment and install dependencies:

```bash
python -m venv .venv
source .venv/bin/activate   # Windows: .venv\\Scripts\\activate
pip install -r requirements.txt
```

1. Run the initial scrapers (example):

```bash
python scripts/run_scrapers.py --league "premier-league" --season "2023"
```

Data will be written under `data/` as raw JSON and odds timeseries.

To capture OpenFootball response bytes and a separate manifest for each fetch:

```powershell
.\.venv\Scripts\python.exe -m scripts.fetch_openfootball --season 2026-27 --league premier-league --outdir data\processed --capture-dir data\source_captures\openfootball
```

Snapshots are content-addressed; capture manifests retain each observation and
the provider's commit timestamp separately. The registered capture workflow
persists the registry entry, capture run, source rows, and capture-manifest hash.
For sources declaring `first_observed_at_capture`, it records the capture clock
as the time this system first observed the exact bytes. This is an effective
system-access bound for later predictions, not provider publication time.
Sources without that capability remain unknown. OpenFootball row positions are
not stable provider match IDs, and a Git commit timestamp is never treated as
source availability. Legacy historical rows without verified availability
remain ineligible for strict as-of selection and may only be used
retrospectively.

To capture and persist a registered source (requires `DATABASE_URL` or an
explicit `--database-url`):

```powershell
.\.venv\Scripts\python.exe -m scripts.manage_sources --capture-root data\captures --database-url $env:DATABASE_URL --season 2026-27 --league premier-league capture openfootball.premier-league
.\.venv\Scripts\python.exe -m scripts.manage_sources --capture-root data\captures --database-url $env:DATABASE_URL --league premier-league --fdco-file data\raw\football-data-co-uk\premier-league_2324.csv capture football-data.co.uk.local-files
```

The saved `CaptureRun` and `SourceRecord` references preserve the exact capture
manifest and snapshot hashes. Successful persistence alone does not establish
availability unless the registration explicitly declares the first-observed
capture capability.

The authenticated football-data.org v4 Premier League capture is registered as
`football-data.org.premier-league` and is enabled only when
`FOOTBALL_DATA_ORG_TOKEN` is set. It preserves the provider match ID
(`id`), UTC kickoff (`utcDate`), data-change bound (`lastUpdated`), the exact
provider payload, and the result-finality contract over `status` and
`score.fullTime.*`. Without the token the source is disabled and no request is
made; the token is never logged or persisted. See
`docs/providers/football_data_org.md` for capability, licensing, and operational
details.

1. Start the read-only API (PostgreSQL must be running and `.env` configured):

```powershell
.\.venv\Scripts\python.exe -m uvicorn src.api.app:app --host 127.0.0.1 --port 8000
```

The API documentation is available at `http://127.0.0.1:8000/docs`. Read-only routes expose health, matches, predictions, model versions, and `/upcoming-predictions`. The upcoming route reports strict attempts for all seven required markets, including unavailable and unattempted markets; it does not invent probabilities or write records.

Build an evidence-aware training dataset from database-backed as-of selections. The feature cutoff file is a JSON object mapping target match UUIDs to timezone-aware prediction cutoffs; the label cutoff is a separate, explicit time at which final target results are selected:

```powershell
.\.venv\Scripts\python.exe -m src.features.feature_builder --prediction-mode STRICT_PRE_MATCH --prediction-cutoffs data\processed\prediction_cutoffs.json --label-cutoff 2026-11-09T23:59:59Z --league <league> --season <season> --feature-version <feature-version> --schema-version <schema-version> --feature-generation-version <build-id> --out data\processed\training_dataset.parquet
```

Train and optionally register only from that evidence-aware artifact. `DATABASE_URL` may be supplied in the environment or `.env` file. Each registered run receives a new training-run UUID. The current single-model evaluation is recorded as `failed` for promotion because it does not establish a baseline comparison and uncertainty; finite metrics alone do not qualify a model.
The schema must already be at the repository Alembic head before training; training does not apply migrations. The current head is `0011_prediction_evaluation`.

```powershell
.\.venv\Scripts\python.exe -m src.models.train_baseline --training-data data\processed\training_dataset.parquet --register-model --model-id <model-family-uuid> --model-version <model-version> --feature-version <feature-version>
```

The run records a structured configuration, code/runtime identity, split boundaries, dataset hash and test-only metrics. Dataset copies are content-addressed under `models/datasets/`; run reports are under `models/runs/`; registered model artifacts are version-specific under `models/artifacts/` and are never replaced with different bytes. Prediction loading verifies the stored artifact and configuration hashes. Evaluation history and the active-model selector are separate records; a passing training evaluation does not activate a version automatically.

For all seven required markets, the strict coordinator continues independently when one market is ineligible. It only registers models when explicitly supplied market-to-family IDs and a version:

```powershell
.\.venv\Scripts\python.exe -m scripts.train_required_markets --prediction-cutoffs data\processed\prediction_cutoffs.json --label-cutoff 2026-11-09T23:59:59Z --feature-version <feature-version> --schema-version <schema-version> --feature-generation-version <build-id> --output-dir models\strict_market_runs
```

Generate strict upcoming attempts from the active model per market, append settlements from persisted result observations, and persist online evaluation evidence against the registered training-frequency baseline:

```powershell
.\.venv\Scripts\python.exe -m scripts.predict_upcoming --criteria-version <version> --minimum-validation-examples 20 --maximum-validation-log-loss 1.0 --maximum-calibration-error 0.1 --minimum-feature-coverage 0.8 --minimum-source-coverage 0.8 --maximum-uncertainty 0.5
.\.venv\Scripts\python.exe -m scripts.settle_predictions --result-observation-id <result-observation-uuid>
.\.venv\Scripts\python.exe -m scripts.evaluate_settled_predictions --model-id <model-family-uuid> --model-version <version> --market-identity-sha256 <market-sha256> --period-start 2026-01-01T00:00:00Z --period-end 2026-12-31T23:59:59Z --minimum-final-predictions 30
```

Promoting requires both the passed training evaluation and a passed strict online prediction evaluation with sufficient final settlements and a positive paired event-group bootstrap lower bound. Rejected and deferred decisions retain their evidence without activating the model:

```powershell
.\.venv\Scripts\python.exe -m scripts.promote_model --model-id <model-family-uuid> --model-version <version> --training-evaluation-id <training-evaluation-uuid> --prediction-evaluation-id <prediction-evaluation-uuid> --decision promoted --reason <reason>
```

Synthetic integration evidence is not production-eligible. When no genuine strict dataset or evaluation is available, models remain inactive and online attempts are reported as unavailable.

Use `--random-seed` to select and record a reproducible seed. The legacy CSV/Parquet join is available only with `--legacy-exploratory`; it writes separately named artifacts, is marked `LEGACY_EXPLORATORY_NOT_EVIDENCE_SAFE`, and cannot be registered as a model.

Generate and persist predictions from a feature parquet file using a JSON manifest keyed by the exact canonical `match_id` values. Each entry must provide an explicit timezone-aware cutoff, feature-generation/schema versions, a source snapshot ID, and the contributing persisted source-record UUIDs. Every referenced source record must have known availability no later than the cutoff.

```json
{
  "<canonical-match-uuid>": {
    "prediction_cutoff": "2026-10-26T12:00:00Z",
    "feature_generation_version": "git:<feature-builder-commit>",
    "schema_version": "features-v1",
    "snapshot_id": "<source-snapshot-id>",
    "source_record_ids": ["<source-record-uuid>"]
  }
}
```

Run the writer with the registered model revision and an explicit probability threshold for converting the over-2.5 probability into a class decision:

```powershell
.\.venv\Scripts\python.exe scripts\persist_predictions.py --features data\processed\features_batch.parquet --manifest data\processed\prediction_manifest.json --model-id <model-family-uuid> --model-version <model-version> --decision-threshold 0.5
```

The writer stores predictions with status `generated` in one database transaction. Manifest coverage must match the feature file exactly; missing/unknown availability or a missing database reference rejects the transaction.

Notes

- This is an initial scaffold. Scrapers are best-effort and may require adjustments for site changes and ToS compliance.
