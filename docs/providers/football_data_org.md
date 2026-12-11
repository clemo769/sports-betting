# football-data.org provider integration

Status: adapter implemented and unit/integration tested. Live authenticated capture,
capture persistence, snapshot replay recovery, and canonical linking were verified
on 2026-12-10 with the configured `FOOTBALL_DATA_ORG_TOKEN`. Unauthenticated
requests remain unsupported and return HTTP 403.

## Why this provider

football-data.org v4 was selected as the single additional independent source for
Premier League fixtures because it supplies:

- A provider-issued match identifier (`matches[].id`).
- Stable provider team identifiers (`homeTeam.id`, `awayTeam.id`).
- UTC kickoff instants (`utcDate`).
- Fixture status (`SCHEDULED`, `FINISHED`, `POSTPONED`, `CANCELLED`, ...).
- Full-time scores (`score.fullTime.home`, `score.fullTime.away`).
- A data-change bound (`lastUpdated`) suitable for deterministic schedule
  revisions.
- A documented authenticated API with a free tier and bounded request rate.

The integration is intentionally limited to Premier League fixture/result
evidence. It does not claim corners, cards, shots, or fouls coverage from this
feed. Those markets remain dependent on other evidence and are not made ready by
this provider alone.

## Authentication and operation

Set the token in the environment (never in source control):

```powershell
$env:FOOTBALL_DATA_ORG_TOKEN = "<token>"
```

The source is disabled unless that variable is present at registry construction.
The token is sent only as the `X-Auth-Token` header to
`https://api.football-data.org/v4/competitions/PL/matches` and is never persisted
or logged.

Manual capture:

```powershell
.\.venv\Scripts\python.exe -m scripts.manage_sources `
  --capture-root data\captures `
  --database-url $env:DATABASE_URL `
  --season 2026-27 `
  --league premier-league `
  capture football-data.org.premier-league
```

The workflow `.github/workflows/prospective-capture.yml` runs the registered
source through `run-due` with a six-hour interval when the
`FOOTBALL_DATA_ORG_TOKEN` repository secret is configured.

## Evidence contract

- Snapshot bytes are hashed with SHA-256 and stored content-addressed by the
  existing capture orchestrator.
- `matches[].id` is recorded as a verified provider logical record ID.
- `matches[].lastUpdated` is used as the schedule revision value and the
  evidence ordering reference when present.
- The original match object is retained under `provider_payload` in
  `raw_reference`.
- Result finality uses the explicit contract fields `status`,
  `score.fullTime.home`, and `score.fullTime.away`; the accepted final value is
  `FINISHED`.
- Availability remains `unknown` until the existing capture-evidence binder
  records first observation. `lastUpdated` is a data-change bound, not a
  provider publication timestamp.
- Cancelled/postponed fixtures remain ineligible for corroboration and are
  classified explicitly by the linker.

## Known limitations

- Live capture, snapshot persistence, recovery replay, and canonical linking were
  verified with the token on 2026-12-10. Sustained production collection still
  requires the free-tier licensing/retention review below; do not exceed
  documented rate limits.
- Match statistics for corners, cards, shots, and fouls are not assumed from
  this endpoint.
- Other candidates checked during discovery were not selected:
  API-Football (HTTP 403 without key), Sportmonks (HTTP 401 without token),
  TheSportsDB (test key only; 15-event test data, non-production), and
  FixtureDownload (rejected because its terms prohibit the intended storage /
  redistribution use).
