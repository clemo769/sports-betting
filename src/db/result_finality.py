"""Evidence contract for final, interim, and unknown result observations."""

import json
from typing import Any, TypeGuard
from uuid import UUID
from datetime import datetime, timezone

from src.source_evidence import canonical_content_sha256, is_evidence_dict, is_evidence_list


RESULT_FINALITY_SCHEMA = "result-finality-v1"
OBSERVATION_TIME_SCHEMA = "result-observation-time-v1"
SOURCE_RESULT_FINALITY_CONTRACT_SCHEMA = "source-result-finality-contract-v1"
FINALITY_STATUSES = {"final", "non_final", "unknown"}


def _is_score_sequence(value: object) -> TypeGuard[list[Any] | tuple[Any, ...]]:
    return isinstance(value, (list, tuple))


def capture_observation_time(recorded_at: datetime, *, caller_reported_at: datetime | None = None) -> dict[str, Any]:
    recorded_at_utc = recorded_at.astimezone(timezone.utc)
    return {
        "schema_version": OBSERVATION_TIME_SCHEMA,
        "status": "verified",
        "basis": "application_capture_clock",
        "recorded_at": recorded_at_utc.isoformat(),
        "caller_reported_at": caller_reported_at.astimezone(timezone.utc).isoformat()
        if caller_reported_at is not None else None,
        "caller_reported_at_status": "unverified" if caller_reported_at is not None else "not_supplied",
    }


def validate_observation_time_evidence(
    result_data: dict[str, Any],
    observed_at: datetime,
) -> str:
    evidence = result_data.get("observation_time_evidence")
    if evidence is None:
        return "unknown"
    if not is_evidence_dict(evidence) or evidence.get("schema_version") != OBSERVATION_TIME_SCHEMA:
        raise ValueError("observation_time_evidence has an unsupported schema")
    if evidence.get("status") != "verified" or evidence.get("basis") != "application_capture_clock":
        raise ValueError("observation_time_evidence is not a verified application capture time")
    try:
        recorded_at = datetime.fromisoformat(str(evidence.get("recorded_at")).replace("Z", "+00:00"))
    except (TypeError, ValueError):
        raise ValueError("observation_time_evidence.recorded_at must be timezone-aware") from None
    if recorded_at.tzinfo is None or recorded_at.utcoffset() is None:
        raise ValueError("observation_time_evidence.recorded_at must be timezone-aware")
    if recorded_at.astimezone(timezone.utc) != observed_at.astimezone(timezone.utc):
        raise ValueError("observation_time_evidence does not match observed_at")
    if evidence.get("caller_reported_at") is not None and evidence.get("caller_reported_at_status") != "unverified":
        raise ValueError("caller-supplied observation timestamps must remain unverified")
    return "verified"


def _reference(raw_reference: str | dict[str, Any] | None) -> dict[str, Any]:
    if isinstance(raw_reference, dict):
        return raw_reference
    if not isinstance(raw_reference, str) or not raw_reference:
        return {}
    try:
        parsed = json.loads(raw_reference)
    except (TypeError, ValueError):
        return {}
    return parsed if is_evidence_dict(parsed) else {}


def _source_row(reference: dict[str, Any]) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]] | None:
    evidence = reference.get("source_row_evidence")
    if not is_evidence_dict(evidence) or evidence.get("schema_version") != "source-row-evidence-v1":
        return None
    row = evidence.get("row")
    identity = evidence.get("identity")
    snapshot = evidence.get("snapshot")
    if not is_evidence_dict(row) or not is_evidence_dict(identity) or not is_evidence_dict(snapshot):
        raise ValueError("source-row evidence is incomplete for result finality")
    raw_content = row.get("raw_content")
    if row.get("content_sha256") != canonical_content_sha256(raw_content):
        raise ValueError("source-row content hash mismatch while validating result finality")
    row_identity = identity.get("snapshot_scoped_row_id")
    if not isinstance(row_identity, str) or not row_identity:
        raise ValueError("source-row identity is missing while validating result finality")
    return evidence, row, {**snapshot, "snapshot_row_identity": row_identity}


def _fields(raw_content: Any) -> dict[str, Any]:
    if is_evidence_dict(raw_content):
        columns = raw_content.get("columns")
        values = raw_content.get("values")
        if is_evidence_list(columns) and is_evidence_list(values) and len(columns) == len(values):
            result = {str(column).strip().casefold(): value for column, value in zip(columns, values)}
            result.update({str(key).strip().casefold(): value for key, value in raw_content.items() if key not in {"columns", "values"}})
            return result
        return {str(key).strip().casefold(): value for key, value in raw_content.items()}
    return {}


def _path_value(raw_content: Any, path: str) -> Any:
    current = raw_content
    for part in path.split("."):
        if is_evidence_dict(current):
            current = current.get(part)
        else:
            return None
    return current


def _resolve_contract_field(raw_content: Any, path: str) -> Any:
    """Resolve a contract field path, supporting nested dotted keys case-insensitively."""
    if not isinstance(path, str) or not path.strip():
        return None
    current = raw_content
    for part in path.split("."):
        if not is_evidence_dict(current):
            return None
        matched = None
        for key, value in current.items():
            if str(key).strip().casefold() == part.strip().casefold():
                matched = value
                break
        if matched is None:
            return None
        current = matched
    return current


def _goal(value: Any) -> int | None:
    if isinstance(value, bool) or value is None:
        return None
    try:
        parsed = int(value)
        if str(value).strip() != str(parsed) and not isinstance(value, int):
            return None
    except (TypeError, ValueError, OverflowError):
        return None
    return parsed if parsed >= 0 else None


def _result_scores(result_data: dict[str, Any]) -> tuple[int | None, int | None]:
    return _goal(result_data.get("home_goals")), _goal(result_data.get("away_goals"))


def _finality_payload(
    *,
    status: str,
    reason: str | None = None,
    evidence_basis: str | None = None,
    evidence_fields: list[str] | None = None,
    evidence_values: dict[str, Any] | None = None,
    source_record_id: UUID | None = None,
    snapshot_row_identity: str | None = None,
    row_content_sha256: str | None = None,
) -> dict[str, Any]:
    return {
        "schema_version": RESULT_FINALITY_SCHEMA,
        "status": status,
        "reason": reason,
        "evidence_basis": evidence_basis,
        "evidence_fields": evidence_fields or [],
        "evidence_values": evidence_values or {},
        "source_record_id": str(source_record_id) if source_record_id else None,
        "snapshot_row_identity": snapshot_row_identity,
        "row_content_sha256": row_content_sha256,
    }


def derive_provider_result_finality(
    *,
    source: str,
    source_record_id: UUID,
    raw_reference: str | dict[str, Any] | None,
    result_data: dict[str, Any],
) -> dict[str, Any]:
    """Classify only provider fields whose final-result meaning is explicit in the adapter."""
    reference = _reference(raw_reference)
    source_row = _source_row(reference)
    if source_row is None:
        return _finality_payload(
            status="unknown",
            reason="versioned_source_row_evidence_missing",
            source_record_id=source_record_id,
        )
    evidence, row, snapshot = source_row
    raw_content = row.get("raw_content")
    row_hash = row.get("content_sha256")
    row_fields = _fields(raw_content)

    if source == "football-data.co.uk":
        basis = "fdco_full_time_goal_fields"
        evidence_fields = ["FTHG", "FTAG"]
        scores = (_goal(row_fields.get("fthg")), _goal(row_fields.get("ftag")))
    elif source == "openfootball":
        basis = "openfootball_score_ft"
        evidence_fields = ["score.ft"]
        full_time = _path_value(raw_content, "score.ft")
        scores = (
            (_goal(full_time[0]), _goal(full_time[1]))
            if _is_score_sequence(full_time) and len(full_time) == 2
            else (None, None)
        )
    else:
        adapter = evidence.get("adapter_enrichment")
        contract = adapter.get("result_finality_contract") if is_evidence_dict(adapter) else None
        if not is_evidence_dict(contract) or contract.get("schema_version") != SOURCE_RESULT_FINALITY_CONTRACT_SCHEMA:
            return _finality_payload(
                status="unknown",
                reason="provider_finality_contract_unavailable",
                source_record_id=source_record_id,
                snapshot_row_identity=snapshot["snapshot_row_identity"],
                row_content_sha256=row_hash,
            )
        status_field = contract.get("status_field")
        final_value = contract.get("final_value")
        home_score_field = contract.get("home_score_field")
        away_score_field = contract.get("away_score_field")
        basis = contract.get("evidence_basis")
        if any(not isinstance(value, str) or not value.strip() for value in (
            status_field, final_value, home_score_field, away_score_field, basis
        )):
            raise ValueError("source result finality contract has incomplete field declarations")
        evidence_fields = [status_field, home_score_field, away_score_field]
        status_value = _resolve_contract_field(raw_content, status_field.strip())
        if status_value != final_value:
            return _finality_payload(
                status="unknown",
                reason="source_result_status_not_final",
                evidence_basis=basis,
                evidence_fields=evidence_fields,
                source_record_id=source_record_id,
                snapshot_row_identity=snapshot["snapshot_row_identity"],
                row_content_sha256=row_hash,
            )
        scores = (
            _goal(_resolve_contract_field(raw_content, home_score_field.strip())),
            _goal(_resolve_contract_field(raw_content, away_score_field.strip())),
        )

    if scores[0] is None or scores[1] is None:
        return _finality_payload(
            status="unknown",
            reason="provider_full_time_score_missing",
            evidence_basis=basis,
            evidence_fields=evidence_fields,
            source_record_id=source_record_id,
            snapshot_row_identity=snapshot["snapshot_row_identity"],
            row_content_sha256=row_hash,
        )
    expected_scores = _result_scores(result_data)
    if scores != expected_scores:
        raise ValueError("result scores do not match the provider's final-score source fields")
    return _finality_payload(
        status="final",
        evidence_basis=basis,
        evidence_fields=evidence_fields,
        evidence_values={"home_goals": scores[0], "away_goals": scores[1]},
        source_record_id=source_record_id,
        snapshot_row_identity=snapshot["snapshot_row_identity"],
        row_content_sha256=row_hash,
    )


def explicit_non_final_result_evidence(
    *,
    source_record_id: UUID,
    raw_reference: str | dict[str, Any] | None,
    evidence_basis: object,
    evidence_fields: object,
) -> dict[str, Any]:
    """Build a non-final marker only from named fields present in the immutable source row."""
    reference = _reference(raw_reference)
    source_row = _source_row(reference)
    if source_row is None:
        raise ValueError("non-final result evidence requires versioned source-row evidence")
    _, row, snapshot = source_row
    if not isinstance(evidence_basis, str) or not evidence_basis.strip():
        raise ValueError("non-final result evidence requires evidence_basis")
    if (
        not is_evidence_list(evidence_fields)
        or not evidence_fields
        or any(not isinstance(field, str) or not field.strip() for field in evidence_fields)
    ):
        raise ValueError("non-final result evidence requires evidence_fields")
    raw_content = row.get("raw_content")
    values = {field: _path_value(raw_content, field) for field in evidence_fields}
    if any(value is None for value in values.values()):
        raise ValueError("non-final evidence fields are not present in the source row")
    return _finality_payload(
        status="non_final",
        evidence_basis=evidence_basis,
        evidence_fields=evidence_fields,
        evidence_values=values,
        source_record_id=source_record_id,
        snapshot_row_identity=snapshot["snapshot_row_identity"],
        row_content_sha256=row["content_sha256"],
    )


def validate_observation_finality(
    result_data: dict[str, Any],
    source_record: Any | None,
) -> dict[str, Any]:
    """Validate stored finality against its linked immutable source row; legacy rows stay unknown."""
    stored = result_data.get("result_finality")
    if stored is None:
        return _finality_payload(status="unknown", reason="legacy_finality_evidence_missing")
    if not is_evidence_dict(stored) or stored.get("schema_version") != RESULT_FINALITY_SCHEMA:
        raise ValueError("result_finality has an unsupported schema")
    status = stored.get("status")
    if status not in {"final", "non_final", "unknown"}:
        raise ValueError("result_finality status must be final, non_final, or unknown")
    if status == "unknown":
        if stored.get("source_record_id") is not None and (
            source_record is None or str(source_record.source_record_id) != stored.get("source_record_id")
        ):
            raise ValueError("unknown result finality source_record_id does not match observation linkage")
        return stored
    if source_record is None:
        raise ValueError("finality evidence requires a linked source record")

    if status == "final":
        expected = derive_provider_result_finality(
            source=source_record.source,
            source_record_id=source_record.source_record_id,
            raw_reference=source_record.raw_reference,
            result_data=result_data,
        )
    else:
        basis = stored.get("evidence_basis")
        fields = stored.get("evidence_fields")
        expected = explicit_non_final_result_evidence(
            source_record_id=source_record.source_record_id,
            raw_reference=source_record.raw_reference,
            evidence_basis=basis,
            evidence_fields=fields,
        )
    if expected != stored:
        raise ValueError("result_finality evidence does not match the linked source row")
    return expected
