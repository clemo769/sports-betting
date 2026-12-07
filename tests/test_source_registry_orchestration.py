from datetime import datetime, timedelta, timezone
import json

import pytest

from src.ingestion.source_registry import (
    CaptureArtifact,
    CaptureOrchestrator,
    SourceRegistration,
    SourceRegistry,
)
from src.ingestion.registered_adapters import fdco_file_adapter


NOW = datetime(2026, 12, 7, 12, tzinfo=timezone.utc)


def registration(*, source_key="provider.comp", interval=timedelta(hours=1), enabled=True):
    return SourceRegistration(
        source_key=source_key,
        provider="provider",
        sport="football",
        competitions=("comp",),
        data_types=("fixtures", "results"),
        adapter_entrypoint="tests.fake_adapter",
        reliability_class="test-only",
        provenance_class="synthetic-test-evidence",
        availability_capabilities=("capture_time_only",),
        capture_interval=interval,
        enabled=enabled,
    )


def test_due_sources_respects_capture_interval_and_manual_only_sources(tmp_path):
    registry = SourceRegistry((registration(), registration(source_key="provider.manual", interval=None)))
    assert [item.source_key for item in registry.due_sources(tmp_path, now=NOW)] == ["provider.comp"]

    orchestrator = CaptureOrchestrator(registry, tmp_path, {"provider.comp": lambda: CaptureArtifact(b"x", {})})
    orchestrator.run_source("provider.comp", now=NOW)
    assert registry.due_sources(tmp_path, now=NOW + timedelta(minutes=59)) == ()
    assert [item.source_key for item in registry.due_sources(tmp_path, now=NOW + timedelta(hours=1))] == ["provider.comp"]


def test_capture_manifest_verifies_and_duplicate_content_skips_persistence(tmp_path):
    registry = SourceRegistry((registration(),))
    persisted = []
    orchestrator = CaptureOrchestrator(
        registry,
        tmp_path,
        {"provider.comp": lambda: CaptureArtifact(b"immutable snapshot", {"provider_publication_timestamp": None}, ({"id": "1"},))},
        persist=lambda source, result, records: persisted.append((source.source_key, result.capture_id, records)),
    )

    first = orchestrator.run_source("provider.comp", now=NOW)
    second = orchestrator.run_source("provider.comp", now=NOW + timedelta(seconds=1))

    assert first.status == "succeeded"
    assert second.status == "duplicate"
    assert first.snapshot_sha256 == second.snapshot_sha256
    assert len(persisted) == 2
    assert len(persisted[0][2]) == 1
    assert persisted[1][2] == ()
    assert orchestrator.verify(first)["metadata"]["provider_publication_timestamp"] is None
    assert registry.status(tmp_path, "provider.comp")["last_successful_capture"] == second.capture_observed_at.isoformat()


def test_changed_content_is_a_new_capture_revision_without_inventing_parent(tmp_path):
    registry = SourceRegistry((registration(),))
    contents = iter((b"revision-one", b"revision-two"))
    orchestrator = CaptureOrchestrator(
        registry,
        tmp_path,
        {"provider.comp": lambda: CaptureArtifact(next(contents), {"provider_revision": None})},
    )
    first = orchestrator.run_source("provider.comp", now=NOW)
    second = orchestrator.run_source("provider.comp", now=NOW + timedelta(seconds=1))
    manifest = orchestrator.verify(second)

    assert first.status == second.status == "succeeded"
    assert first.snapshot_sha256 != second.snapshot_sha256
    assert manifest["metadata"]["provider_revision"] is None
    assert manifest["previous_capture_id"] == first.capture_id


def test_failed_capture_is_retained_and_reported(tmp_path):
    registry = SourceRegistry((registration(),))

    def fail():
        raise OSError("provider offline")

    orchestrator = CaptureOrchestrator(registry, tmp_path, {"provider.comp": fail})
    result = orchestrator.run_source("provider.comp", now=NOW)

    assert result.status == "failed"
    assert result.error == "provider offline"
    assert orchestrator.verify(result)["error_type"] == "OSError"
    assert registry.status(tmp_path, "provider.comp")["capture_status"] == "failed"


def test_persistence_failure_is_reported_as_separate_append_only_run(tmp_path):
    registry = SourceRegistry((registration(),))
    orchestrator = CaptureOrchestrator(
        registry,
        tmp_path,
        {"provider.comp": lambda: CaptureArtifact(b"captured", {})},
        persist=lambda *_: (_ for _ in ()).throw(RuntimeError("db unavailable")),
    )
    result = orchestrator.run_source("provider.comp", now=NOW)
    assert result.status == "failed"
    assert orchestrator.verify(result)["failure_stage"] == "persistence"
    assert len(list((tmp_path / "runs").glob("*.json"))) == 2


def test_manifest_tampering_is_rejected(tmp_path):
    registry = SourceRegistry((registration(),))
    orchestrator = CaptureOrchestrator(
        registry,
        tmp_path,
        {"provider.comp": lambda: CaptureArtifact(b"snapshot", {}, ())},
    )
    result = orchestrator.run_source("provider.comp", now=NOW)
    result.manifest_path.write_text(json.dumps({"capture_id": "tampered"}), encoding="utf-8")
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        orchestrator.verify(result)


def test_tampered_run_is_not_accepted_as_scheduler_history(tmp_path):
    registry = SourceRegistry((registration(),))
    orchestrator = CaptureOrchestrator(
        registry,
        tmp_path,
        {"provider.comp": lambda: CaptureArtifact(b"snapshot", {})},
    )
    result = orchestrator.run_source("provider.comp", now=NOW)
    result.manifest_path.write_text('{"status":"succeeded"}', encoding="utf-8")
    with pytest.raises(ValueError, match="failed verification"):
        registry.due_sources(tmp_path, now=NOW + timedelta(days=1))


def test_naive_capture_time_and_disabled_sources_are_rejected(tmp_path):
    registry = SourceRegistry((registration(enabled=False),))
    orchestrator = CaptureOrchestrator(registry, tmp_path, {"provider.comp": lambda: CaptureArtifact(b"x", {})})
    with pytest.raises(ValueError, match="disabled"):
        orchestrator.run_source("provider.comp", now=NOW)
    with pytest.raises(ValueError, match="timezone-aware"):
        CaptureOrchestrator(SourceRegistry((registration(),)), tmp_path, {}).run_due(now=datetime(2026, 12, 7, 12))


def test_existing_fdco_adapter_produces_capture_artifact_without_fabricated_availability(tmp_path):
    path = tmp_path / "premier-league_2324.csv"
    content = "Div,Date,Time,HomeTeam,AwayTeam,FTHG,FTAG\nE0,11/08/2023,15:00,Burnley,Man City,0,3\n"
    path.write_text(content, encoding="utf-8")
    artifact = fdco_file_adapter(csv_path=path)()

    assert artifact.content == path.read_bytes()
    assert artifact.metadata["availability_status"] == "unknown"
    assert artifact.metadata["source_publication_timestamp"] is None
    assert len(artifact.records) == 1
    assert artifact.records[0]["source_available_ts"] is None
    assert len(artifact.lineage["source_record_ids"]) == 1