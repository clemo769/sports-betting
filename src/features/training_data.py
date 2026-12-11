"""Build and validate evidence-aware historical training datasets."""

from collections.abc import Iterable, Mapping
from datetime import datetime, timezone
import hashlib
from io import BytesIO
import json
import math
from pathlib import Path
from typing import Any
from uuid import UUID
from decimal import Decimal

import pandas as pd
from src.db.as_of import AsOfSelectionRepository, AsOfSelectionService
from src.db.models import Match
from src.db.repositories import MatchRepository
from src.db.session import create_session_factory
from src.features.feature_builder import build_as_of_features
from src.features.temporal_contract import validate_timezone_aware_utc
from src.models.artifact_storage import write_immutable_bytes
from src.market_identity import (
    MarketDefinition,
    normalize_sport_code,
    require_sport_pipeline,
)
from src.market_contracts import (
    MarketContractError,
    get_market_contract,
    get_market_contract_by_identity,
)
from src.source_evidence import is_evidence_dict, is_evidence_list
from src.temporal import PredictionMode


TRAINING_DATA_CONTRACT_VERSION = "asof-training-v1"
LABEL_EVIDENCE_SCHEMA = "asof-label-evidence-v1"
LABEL_MARKET = "O/U_2.5"
TRAINING_FEATURE_COLUMNS = ("home_elo", "away_elo", "home_form_last3", "away_form_last3")
TRAINING_COLUMNS = {
    "match_id",
    "sport_code",
    "market_identity_sha256",
    "market_definition_json",
    "match_date_utc",
    "prediction_cutoff",
    "prediction_mode",
    "scheduled_event_time",
    "feature_version",
    "schema_version",
    "feature_generation_version",
    "source_record_ids_json",
    "result_observation_ids_json",
    "source_data_reference_json",
    "label_market",
    "market_key",
    "market_class_order_json",
    "label_value",
    "label_cutoff",
    "label_evidence_json",
    "training_contract_version",
    "training_example_sha256",
    *TRAINING_FEATURE_COLUMNS,
}


def _json_sha256(value: Any) -> str:
    encoded = json.dumps(value, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _timestamp(value: Any, field_name: str) -> datetime:
    if isinstance(value, datetime):
        parsed = value
    else:
        try:
            parsed = datetime.fromisoformat(str(value).replace("Z", "+00:00"))
        except (TypeError, ValueError):
            raise ValueError(f"{field_name} must be an ISO timezone-aware timestamp") from None
    return validate_timezone_aware_utc(parsed, field_name)


def _json_object(value: Any, field_name: str) -> dict[str, Any]:
    if isinstance(value, str):
        try:
            value = json.loads(value)
        except (TypeError, ValueError):
            raise ValueError(f"{field_name} must be valid JSON") from None
    if not is_evidence_dict(value):
        raise ValueError(f"{field_name} must be an object")
    return value


def _json_array(value: Any, field_name: str) -> list[Any]:
    if isinstance(value, str):
        try:
            value = json.loads(value)
        except (TypeError, ValueError):
            raise ValueError(f"{field_name} must be valid JSON") from None
    if not is_evidence_list(value):
        raise ValueError(f"{field_name} must be an array")
    return value


def _feature_values(row: Any) -> dict[str, float | None]:
    values: dict[str, float | None] = {}
    for name in TRAINING_FEATURE_COLUMNS:
        value = row[name]
        if pd.isna(value):
            values[name] = None
            continue
        numeric = float(value)
        if not math.isfinite(numeric):
            raise ValueError(f"training feature {name} must be finite or null")
        values[name] = numeric
    return values


def _market_result_values(result_data: Mapping[str, Any]) -> dict[str, Any]:
    values = dict(result_data)
    stats = result_data.get("fdco_stats")
    if isinstance(stats, Mapping):
        for source_key, target_key in {
            "hc": "home_corners", "ac": "away_corners",
            "hy": "home_yellows", "ay": "away_yellows",
            "hr": "home_reds", "ar": "away_reds",
            "hthg": "half_time_home_goals", "htag": "half_time_away_goals",
        }.items():
            if stats.get(source_key) is not None:
                values[target_key] = stats[source_key]
    return values


def _feature_selection_identity(reference: dict[str, Any], match_id: str) -> dict[str, Any]:
    return {
        "match_id": match_id,
        "prediction_mode": reference.get("prediction_mode"),
        "prediction_cutoff": reference.get("prediction_cutoff"),
        "scheduled_event_time_at_cutoff": reference.get("scheduled_event_time_at_cutoff"),
        "target_match_metadata": reference.get("target_match_metadata"),
        "prior_match_metadata": reference.get("prior_match_metadata"),
        "result_finality_evidence": reference.get("result_finality_evidence"),
        "source_availability_evidence": reference.get("source_availability_evidence"),
        "source_record_ids": reference.get("source_record_ids"),
        "result_observation_ids": reference.get("result_observation_ids"),
        "source_snapshot_ids": reference.get("snapshot_ids"),
    }


def _training_example_identity(
    *,
    match_id: str,
    prediction_cutoff: str,
    scheduled_event_time: str,
    feature_version: str,
    schema_version: str,
    feature_generation_version: str,
    sport_code: str,
    market_identity_sha256: str,
    feature_values: dict[str, float | None],
    source_data_reference: dict[str, Any],
    label_evidence: dict[str, Any],
) -> dict[str, Any]:
    return {
        "training_contract_version": TRAINING_DATA_CONTRACT_VERSION,
        "match_id": match_id,
        "sport_code": sport_code,
        "market_identity_sha256": market_identity_sha256,
        "prediction_mode": PredictionMode.STRICT_PRE_MATCH.value,
        "prediction_cutoff": prediction_cutoff,
        "scheduled_event_time": scheduled_event_time,
        "feature_version": feature_version,
        "schema_version": schema_version,
        "feature_generation_version": feature_generation_version,
        "feature_values": feature_values,
        "source_data_reference": source_data_reference,
        "label_evidence": label_evidence,
    }


def build_as_of_training_dataset(
    target_matches: Iterable[Match],
    *,
    as_of_selector: AsOfSelectionService,
    prediction_cutoffs: Mapping[Any, datetime | str],
    label_cutoff: datetime | str,
    feature_version: str,
    schema_version: str,
    feature_generation_version: str,
    market_key: str = "market_1_ou_25",
    handicap_line: float | None = None,
    feature_rows: Mapping[str, Mapping[str, Any]] | None = None,
) -> pd.DataFrame:
    """Build strict pre-match features with independently selected eligible labels."""
    label_cutoff_utc = _timestamp(label_cutoff, "label_cutoff")
    targets = list(target_matches)
    if not targets:
        raise ValueError("training dataset requires at least one target match")
    sport_codes = {normalize_sport_code(target.sport) for target in targets}
    if len(sport_codes) != 1:
        raise ValueError("training dataset cannot mix sports")
    sport_code = require_sport_pipeline(next(iter(sport_codes)), {"football"})
    persisted_market_key = market_key
    contract_key = market_key
    if market_key == "market_5_ah":
        if handicap_line is None:
            raise ValueError("strict Asian Handicap training requires an explicit handicap_line")
        persisted_market_key = f"market_5_ah@{Decimal(str(handicap_line)).normalize()}"
    market_contract = get_market_contract(contract_key, handicap_line=handicap_line)
    market_definition = market_contract.definition
    if market_definition.sport_code != sport_code:
        raise ValueError("market contract sport does not match training targets")
    label_market = LABEL_MARKET if market_key == "market_1_ou_25" else persisted_market_key
    target_by_id = {str(target.match_id): target for target in targets}
    if feature_rows is None:
        features = build_as_of_features(
            targets,
            as_of_selector=as_of_selector,
            prediction_cutoffs=prediction_cutoffs,
            prediction_mode=PredictionMode.STRICT_PRE_MATCH,
            feature_version=feature_version,
            schema_version=schema_version,
            feature_generation_version=feature_generation_version,
        )
        features_by_id = {row["match_id"]: row for _, row in features.iterrows()}
    else:
        features_by_id = {
            str(match_id): dict(row) for match_id, row in feature_rows.items()
        }
        if set(features_by_id) != set(target_by_id):
            raise ValueError("feature snapshots must cover exactly the target matches")
        for match_id, feature_row in features_by_id.items():
            if feature_row.get("prediction_mode") != PredictionMode.STRICT_PRE_MATCH.value:
                raise ValueError(f"feature row {match_id} is not STRICT_PRE_MATCH")
            row_cutoff = _timestamp(feature_row.get("prediction_cutoff"), "prediction_cutoff")
            expected_cutoff = _timestamp(
                prediction_cutoffs.get(match_id, prediction_cutoffs.get(UUID(match_id))),
                "prediction_cutoff",
            )
            if row_cutoff != expected_cutoff:
                raise ValueError(f"feature row {match_id} cutoff does not match prediction cutoffs")
            row_event = _timestamp(feature_row.get("scheduled_event_time"), "scheduled_event_time")
            if row_event != target_by_id[match_id].event_time.astimezone(timezone.utc):
                raise ValueError(f"feature row {match_id} event time does not match target fixture")
    rows: list[dict[Any, Any]] = []

    for match_id in sorted(features_by_id):
        feature_row = features_by_id[match_id]
        feature_reference = _json_object(
            feature_row["source_data_reference_json"], "source_data_reference_json"
        )
        selection = as_of_selector.select_target_result(
            target_by_id[match_id],
            label_cutoff=label_cutoff_utc,
        )
        target_issues = [
            issue for issue in selection.unresolved_issues
            if issue.match_id == UUID(match_id) and issue.scope == "selection"
        ]
        if target_issues:
            issue_codes = ", ".join(sorted({issue.code for issue in target_issues}))
            raise ValueError(f"target label selection for match {match_id} has unresolved issues: {issue_codes}")

        prediction_cutoff = _timestamp(feature_row["prediction_cutoff"], "prediction_cutoff")
        scheduled_event_time = _timestamp(
            feature_row["scheduled_event_time"], "scheduled_event_time"
        )
        label_scheduled_event_time = selection.target_metadata.event_time
        if label_scheduled_event_time is None:
            raise ValueError(f"target schedule is unresolved at label cutoff for match {match_id}")
        target_metadata = selection.target_metadata.as_dict()
        target_metadata_evidence: dict[str, dict[str, Any]] = {}
        for field in target_metadata["fields"].values():
            for evidence in field["evidence"]:
                target_metadata_evidence[evidence["source_record_id"]] = evidence
        observations = [
            observation
            for observation in selection.selected_result_observations
            if observation.match_id == UUID(match_id)
        ]
        if not observations:
            raise ValueError(f"target label for match {match_id} has no eligible result observation")

        source_by_id = {
            source.source_record_id: source for source in selection.selected_source_records
        }
        label_observations: list[dict[str, Any]] = []
        scores: set[tuple[int, int]] = set()
        result_outcomes: set[str] = set()
        for observation in observations:
            if observation.source_record_id is None:
                raise ValueError(f"target label observation {observation.result_observation_id} has no source record")
            source = source_by_id.get(observation.source_record_id)
            if source is None or source.match_id != UUID(match_id):
                raise ValueError(f"target label observation {observation.result_observation_id} lacks source evidence")
            row_evidence = target_metadata_evidence.get(str(source.source_record_id))
            if row_evidence is None:
                raise ValueError(f"target label source {source.source_record_id} lacks row-identity evidence")
            if (
                observation.availability_status != "verified"
                or observation.finality_status != "final"
                or observation.observation_time_status != "verified"
            ):
                raise ValueError(
                    f"target label observation {observation.result_observation_id} lacks verified availability, finality, or observation time"
                )
            available_at = source.source_available_at
            if available_at is None or available_at > label_cutoff_utc:
                raise ValueError(f"target label source {source.source_record_id} is unavailable at label_cutoff")
            if available_at < label_scheduled_event_time:
                raise ValueError(f"target label source {source.source_record_id} predates the label-cutoff schedule")
            try:
                home_goals = int(observation.result_data["home_goals"])
                away_goals = int(observation.result_data["away_goals"])
            except (KeyError, TypeError, ValueError, OverflowError):
                raise ValueError(f"target label observation {observation.result_observation_id} has invalid score") from None
            if home_goals < 0 or away_goals < 0:
                raise ValueError(f"target label observation {observation.result_observation_id} has negative score")
            try:
                market_outcome = market_contract.result_outcome(
                    _market_result_values(observation.result_data)
                )
            except MarketContractError:
                continue
            scores.add((home_goals, away_goals))
            result_outcomes.add(market_outcome)
            label_observations.append({
                "result_observation_id": str(observation.result_observation_id),
                "source_record_id": str(source.source_record_id),
                "observed_at": observation.observed_at.isoformat(),
                "observation_status": observation.observation_status,
                "availability_status": observation.availability_status,
                "finality_status": observation.finality_status,
                "observation_time_status": observation.observation_time_status,
                "result_data": observation.result_data,
                "source_evidence": {
                    "source": source.source,
                    "source_id": source.source_id,
                    "source_revision": source.source_revision,
                    "availability_basis": source.availability_basis,
                    "availability_status": source.availability_status,
                    "source_available_at": (
                        source.source_available_at.isoformat()
                        if source.source_available_at is not None else None
                    ),
                    "source_available_ref": source.source_available_ref,
                    "source_snapshot_id": source.source_snapshot_id,
                    "source_snapshot_sha256": source.source_snapshot_sha256,
                    "snapshot_row_identity": row_evidence.get("snapshot_row_identity"),
                    "row_content_sha256": row_evidence.get("row_content_sha256"),
                    "revision_evidence": source.revision_evidence,
                },
            })
        if not result_outcomes:
            raise ValueError(f"target label observations lack required fields for market {market_key} on match {match_id}")
        if len(scores) != 1 or len(result_outcomes) != 1:
            raise ValueError(f"target label observations conflict for market {market_key} on match {match_id}")

        label_outcome = next(iter(result_outcomes))
        label_value = market_contract.encode_outcome(label_outcome)
        label_observations.sort(key=lambda item: item["result_observation_id"])
        label_evidence: dict[str, Any] = {
            "schema_version": LABEL_EVIDENCE_SCHEMA,
            "market": label_market,
            "market_key": persisted_market_key,
            "class_order": list(market_contract.label_classes),
            "sport_code": sport_code,
            "market_identity_sha256": market_definition.identity_sha256,
            "match_id": match_id,
            "feature_prediction_cutoff": prediction_cutoff.isoformat(),
            "scheduled_event_time": scheduled_event_time.isoformat(),
            "scheduled_event_time_at_prediction_cutoff": scheduled_event_time.isoformat(),
            "scheduled_event_time_at_label_cutoff": label_scheduled_event_time.isoformat(),
            "label_cutoff": label_cutoff_utc.isoformat(),
            "target_match_metadata": target_metadata,
            "label_value": label_value,
            "result_observations": label_observations,
        }
        feature_values = _feature_values(feature_row)
        training_identity = _training_example_identity(
            match_id=match_id,
            prediction_cutoff=prediction_cutoff.isoformat(),
            scheduled_event_time=scheduled_event_time.isoformat(),
            feature_version=str(feature_row["feature_version"]),
            schema_version=str(feature_row["schema_version"]),
            feature_generation_version=str(feature_row["feature_generation_version"]),
            sport_code=sport_code,
            market_identity_sha256=market_definition.identity_sha256,
            feature_values=feature_values,
            source_data_reference=feature_reference,
            label_evidence=label_evidence,
        )
        row = feature_row.to_dict() if hasattr(feature_row, "to_dict") else dict(feature_row)
        row.update(feature_values)
        row.update({
            "sport_code": sport_code,
            "market_identity_sha256": market_definition.identity_sha256,
            "market_definition_json": market_definition.canonical_json,
            "label_market": label_market,
            "market_key": persisted_market_key,
            "market_class_order_json": json.dumps(list(market_contract.label_classes), separators=(",", ":")),
            "label_value": label_value,
            "label_cutoff": label_cutoff_utc.isoformat(),
            "label_evidence_json": json.dumps(
                label_evidence, sort_keys=True, separators=(",", ":")
            ),
            "training_contract_version": TRAINING_DATA_CONTRACT_VERSION,
            "training_example_sha256": _json_sha256(training_identity),
        })
        rows.append(row)

    result = pd.DataFrame(rows)
    return result.sort_values(["match_date_utc", "match_id"], kind="mergesort").reset_index(drop=True)


def validate_training_dataset(dataset: pd.DataFrame) -> pd.DataFrame:
    """Reject incomplete, altered, or legacy rows from strict evidence-aware training."""
    missing = TRAINING_COLUMNS.difference(dataset.columns)
    if missing:
        raise ValueError(f"strict training data is missing columns: {', '.join(sorted(missing))}")
    if dataset.empty:
        raise ValueError("strict training data contains no examples")
    if dataset["match_id"].isna().any() or dataset["match_id"].astype(str).duplicated().any():
        raise ValueError("strict training data requires unique match_id values")
    for version_column in ("feature_version", "schema_version"):
        versions = dataset[version_column].dropna().astype(str)
        if versions.empty or versions.str.strip().eq("").any() or versions.nunique() != 1:
            raise ValueError(f"strict training data requires one non-empty {version_column}")
    if dataset["sport_code"].dropna().astype(str).nunique() != 1:
        raise ValueError("strict training data cannot mix sports")
    if dataset["market_identity_sha256"].dropna().astype(str).nunique() != 1:
        raise ValueError("strict training data cannot mix markets")

    validated_rows: list[dict[Any, Any]] = []
    for _, row in dataset.iterrows():
        match_id = str(row["match_id"])
        try:
            UUID(match_id)
        except ValueError:
            raise ValueError(f"training match_id {match_id!r} must be a UUID") from None
        if row["training_contract_version"] != TRAINING_DATA_CONTRACT_VERSION:
            raise ValueError(f"training row {match_id} has an unsupported training contract")
        if row["prediction_mode"] != PredictionMode.STRICT_PRE_MATCH.value:
            raise ValueError(f"training row {match_id} is not STRICT_PRE_MATCH")
        market_key = str(row["market_key"])
        expected_label_market = LABEL_MARKET if market_key == "market_1_ou_25" else market_key
        if row["label_market"] != expected_label_market:
            raise ValueError(f"training row {match_id} label market/key mismatch")
        sport_code = normalize_sport_code(row["sport_code"])
        if sport_code != str(row["sport_code"]):
            raise ValueError(f"training row {match_id} sport_code is not canonical")
        market_identity = MarketDefinition.from_canonical_identity(
            _json_object(row["market_definition_json"], "market_definition_json")
        )
        if market_identity.sport_code != sport_code or market_identity.identity_sha256 != row["market_identity_sha256"]:
            raise ValueError(f"training row {match_id} market identity does not match its contract")
        market_contract = get_market_contract_by_identity(market_identity.identity_sha256)
        class_order = _json_array(row["market_class_order_json"], "market_class_order_json")
        if class_order != list(market_contract.label_classes):
            raise ValueError(f"training row {match_id} class order does not match market contract")
        if isinstance(row["label_value"], bool) or int(row["label_value"]) not in range(len(class_order)):
            raise ValueError(f"training row {match_id} label_value is outside the market class order")

        cutoff = _timestamp(row["prediction_cutoff"], "prediction_cutoff")
        event_time = _timestamp(row["scheduled_event_time"], "scheduled_event_time")
        label_cutoff = _timestamp(row["label_cutoff"], "label_cutoff")
        if cutoff >= event_time:
            raise ValueError(f"training row {match_id} prediction cutoff must precede its scheduled event")
        if label_cutoff < event_time:
            raise ValueError(f"training row {match_id} label cutoff must not precede its scheduled event")

        source_reference = _json_object(row["source_data_reference_json"], "source_data_reference_json")
        if source_reference.get("prediction_mode") != PredictionMode.STRICT_PRE_MATCH.value:
            raise ValueError(f"training row {match_id} feature reference is not strict")
        if _timestamp(source_reference.get("prediction_cutoff"), "feature reference cutoff") != cutoff:
            raise ValueError(f"training row {match_id} feature reference cutoff mismatch")
        if _timestamp(
            source_reference.get("scheduled_event_time_at_cutoff"), "feature reference scheduled event time"
        ) != event_time:
            raise ValueError(f"training row {match_id} feature reference event time mismatch")
        source_ids = _json_array(row["source_record_ids_json"], "source_record_ids_json")
        observation_ids = _json_array(row["result_observation_ids_json"], "result_observation_ids_json")
        if any(not isinstance(identity, str) for identity in [*source_ids, *observation_ids]):
            raise ValueError(f"training row {match_id} feature evidence IDs must be UUID strings")
        if len(source_ids) != len(set(source_ids)) or len(observation_ids) != len(set(observation_ids)):
            raise ValueError(f"training row {match_id} feature evidence has duplicate IDs")
        try:
            for identity in [*source_ids, *observation_ids]:
                UUID(identity)
        except (TypeError, ValueError):
            raise ValueError(f"training row {match_id} feature evidence contains invalid UUIDs") from None
        if source_reference.get("source_record_ids") != source_ids:
            raise ValueError(f"training row {match_id} source record references mismatch")
        if source_reference.get("result_observation_ids") != observation_ids:
            raise ValueError(f"training row {match_id} observation references mismatch")
        feature_sources = source_reference.get("source_availability_evidence")
        if not is_evidence_list(feature_sources):
            raise ValueError(f"training row {match_id} lacks feature source availability evidence")
        feature_sources_by_id: dict[str, dict[Any, Any]] = {}
        for source in feature_sources:
            if not is_evidence_dict(source) or not isinstance(source.get("source_record_id"), str):
                raise ValueError(f"training row {match_id} has malformed feature source evidence")
            source_id = source["source_record_id"]
            if source_id in feature_sources_by_id:
                raise ValueError(f"training row {match_id} has duplicate feature source evidence")
            feature_sources_by_id[source_id] = source
            if source.get("availability_status") != "verified":
                raise ValueError(f"training row {match_id} feature source availability is not verified")
            capture_evidence = source.get("capture_evidence")
            if is_evidence_dict(capture_evidence) and capture_evidence.get("synthetic_test_fixture") is True:
                raise ValueError(f"training row {match_id} contains synthetic source evidence")
            if _timestamp(source.get("source_available_at"), "feature source available_at") > cutoff:
                raise ValueError(f"training row {match_id} uses a source unavailable at prediction cutoff")
            revision_evidence = source.get("revision_evidence")
            if not is_evidence_dict(revision_evidence) or revision_evidence.get("validation_status") not in {
                "validated", "unavailable"
            }:
                raise ValueError(f"training row {match_id} has invalid or unrepresented source revision evidence")
        if not set(source_ids).issubset(feature_sources_by_id):
            raise ValueError(f"training row {match_id} feature sources lack availability evidence")
        target_metadata = source_reference.get("target_match_metadata")
        if not is_evidence_dict(target_metadata) or target_metadata.get("availability_status") != "verified":
            raise ValueError(f"training row {match_id} target metadata availability is not verified")
        target_fields = target_metadata.get("fields")
        target_event_field = target_fields.get("scheduled_event_time") if is_evidence_dict(target_fields) else None
        if (
            not is_evidence_dict(target_event_field)
            or _timestamp(target_event_field.get("value"), "target metadata event time") != event_time
        ):
            raise ValueError(f"training row {match_id} target metadata does not substantiate its event time")
        prior_metadata = source_reference.get("prior_match_metadata")
        if not is_evidence_list(prior_metadata):
            raise ValueError(f"training row {match_id} prior metadata evidence is missing")
        prior_events = {}
        for prior in prior_metadata:
            fields = prior.get("fields") if is_evidence_dict(prior) else None
            event_field = fields.get("scheduled_event_time") if is_evidence_dict(fields) else None
            if (
                not is_evidence_dict(prior)
                or prior.get("availability_status") != "verified"
                or not isinstance(prior.get("match_id"), str)
                or not is_evidence_dict(event_field)
                or event_field.get("value") is None
            ):
                raise ValueError(f"training row {match_id} prior metadata is unresolved or unverified")
            prior_event_time = _timestamp(event_field["value"], "prior scheduled_event_time")
            if prior_event_time >= event_time or prior_event_time >= cutoff:
                raise ValueError(f"training row {match_id} includes an ineligible prior event")
            prior_events[prior["match_id"]] = prior_event_time
        feature_finality = source_reference.get("result_finality_evidence")
        if not is_evidence_list(feature_finality):
            raise ValueError(f"training row {match_id} lacks feature result-finality evidence")
        finality_by_id: dict[str, dict[Any, Any]] = {}
        for item in feature_finality:
            if not is_evidence_dict(item) or not isinstance(item.get("result_observation_id"), str):
                raise ValueError(f"training row {match_id} has malformed feature finality evidence")
            if item["result_observation_id"] in finality_by_id:
                raise ValueError(f"training row {match_id} has duplicate feature finality evidence")
            observation_match_id = item.get("match_id")
            if observation_match_id not in prior_events:
                raise ValueError(f"training row {match_id} feature result does not reference a prior match")
            observation_event_time = _timestamp(item.get("event_time"), "feature observation event time")
            observed_at = _timestamp(item.get("observed_at"), "feature observation observed_at")
            if observation_event_time != prior_events[observation_match_id]:
                raise ValueError(f"training row {match_id} feature result event time differs from prior metadata")
            if observed_at < observation_event_time or observed_at > cutoff:
                raise ValueError(f"training row {match_id} feature observation time is ineligible")
            if (
                item.get("availability_status") != "verified"
                or item.get("observation_status") not in {"observed", "resolved"}
                or item.get("finality_status") != "final"
                or item.get("observation_time_status") != "verified"
            ):
                raise ValueError(f"training row {match_id} feature result evidence is not strict-eligible")
            source_record_id = item.get("source_record_id")
            if source_record_id not in feature_sources_by_id:
                raise ValueError(f"training row {match_id} feature result source is not referenced")
            result_data = item.get("result_data")
            finality = result_data.get("result_finality") if is_evidence_dict(result_data) else None
            observation_time = (
                result_data.get("observation_time_evidence")
                if is_evidence_dict(result_data) else None
            )
            if (
                not is_evidence_dict(finality)
                or finality.get("status") != "final"
                or finality.get("source_record_id") != source_record_id
                or not is_evidence_dict(observation_time)
                or observation_time.get("status") != "verified"
                or observation_time.get("basis") != "application_capture_clock"
                or _timestamp(observation_time.get("recorded_at"), "feature observation capture time")
                != observed_at
            ):
                raise ValueError(f"training row {match_id} feature result proof is incomplete")
            finality_by_id[item["result_observation_id"]] = item
        if set(finality_by_id) != set(observation_ids):
            raise ValueError(f"training row {match_id} result evidence does not match observation references")
        feature_hash = str(source_reference.get("snapshot_id", ""))
        if not feature_hash.startswith("asof-selection-sha256:") or _json_sha256(
            _feature_selection_identity(source_reference, match_id)
        ) != feature_hash.removeprefix("asof-selection-sha256:"):
            raise ValueError(f"training row {match_id} feature evidence hash mismatch")

        label_evidence = _json_object(row["label_evidence_json"], "label_evidence_json")
        if label_evidence.get("schema_version") != LABEL_EVIDENCE_SCHEMA:
            raise ValueError(f"training row {match_id} has unsupported label evidence")
        if (
            label_evidence.get("match_id") != match_id
            or label_evidence.get("market") != expected_label_market
            or label_evidence.get("market_key") != market_key
            or label_evidence.get("class_order") != list(market_contract.label_classes)
        ):
            raise ValueError(f"training row {match_id} label evidence identity mismatch")
        if (
            label_evidence.get("sport_code") != sport_code
            or label_evidence.get("market_identity_sha256") != market_identity.identity_sha256
        ):
            raise ValueError(f"training row {match_id} label sport/market identity mismatch")
        if _timestamp(label_evidence.get("feature_prediction_cutoff"), "label feature cutoff") != cutoff:
            raise ValueError(f"training row {match_id} label evidence feature cutoff mismatch")
        prediction_schedule = label_evidence.get(
            "scheduled_event_time_at_prediction_cutoff",
            label_evidence.get("scheduled_event_time"),
        )
        if _timestamp(prediction_schedule, "label prediction-cutoff scheduled event time") != event_time:
            raise ValueError(f"training row {match_id} label evidence event time mismatch")
        if _timestamp(label_evidence.get("label_cutoff"), "label evidence cutoff") != label_cutoff:
            raise ValueError(f"training row {match_id} label cutoff mismatch")
        label_target_metadata = label_evidence.get("target_match_metadata")
        if (
            not is_evidence_dict(label_target_metadata)
            or label_target_metadata.get("match_id") != match_id
            or label_target_metadata.get("availability_status") != "verified"
        ):
            raise ValueError(f"training row {match_id} label target metadata is missing or unverified")
        label_target_fields = label_target_metadata.get("fields")
        if not is_evidence_dict(label_target_fields):
            raise ValueError(f"training row {match_id} label metadata event time mismatch")
        label_target_event = label_target_fields.get("scheduled_event_time")
        label_schedule_time = _timestamp(
            label_target_event.get("value") if is_evidence_dict(label_target_event) else None,
            "label target event time",
        )
        declared_label_schedule = label_evidence.get(
            "scheduled_event_time_at_label_cutoff",
            label_evidence.get("scheduled_event_time"),
        )
        if (
            not is_evidence_dict(label_target_event)
            or _timestamp(declared_label_schedule, "label-cutoff scheduled event time") != label_schedule_time
            or label_cutoff < label_schedule_time
        ):
            raise ValueError(f"training row {match_id} label metadata event time mismatch")
        label_row_evidence_by_source: dict[str, dict[Any, Any]] = {}
        for field in label_target_fields.values():
            if not is_evidence_dict(field) or not is_evidence_list(field.get("evidence")):
                raise ValueError(f"training row {match_id} label target metadata has malformed evidence")
            for evidence in field["evidence"]:
                if is_evidence_dict(evidence) and isinstance(evidence.get("source_record_id"), str):
                    label_row_evidence_by_source[evidence["source_record_id"]] = evidence
        if int(label_evidence.get("label_value", -1)) != int(row["label_value"]):
            raise ValueError(f"training row {match_id} label evidence value mismatch")
        observations = label_evidence.get("result_observations")
        if not is_evidence_list(observations) or not observations:
            raise ValueError(f"training row {match_id} has no target result evidence")
        observed_ids: list[str] = []
        source_record_ids: list[str] = []
        scores: set[tuple[int, int]] = set()
        market_outcomes: set[str] = set()
        for item in observations:
            if not is_evidence_dict(item):
                raise ValueError(f"training row {match_id} has malformed result evidence")
            observation_id = item.get("result_observation_id")
            source_record_id = item.get("source_record_id")
            if not isinstance(observation_id, str) or not isinstance(source_record_id, str):
                raise ValueError(f"training row {match_id} has invalid result/source UUID evidence")
            try:
                UUID(observation_id)
                UUID(source_record_id)
            except (TypeError, ValueError):
                raise ValueError(f"training row {match_id} has invalid result/source UUID evidence") from None
            observed_ids.append(observation_id)
            source_record_ids.append(source_record_id)
            if (
                item.get("availability_status") != "verified"
                or item.get("finality_status") != "final"
                or item.get("observation_time_status") != "verified"
                or item.get("observation_status") not in {"observed", "resolved"}
            ):
                raise ValueError(f"training row {match_id} target label is not fully eligible")
            observed_at = _timestamp(item.get("observed_at"), "label observation observed_at")
            if observed_at < event_time or observed_at > label_cutoff:
                raise ValueError(f"training row {match_id} label observation time is ineligible")
            result_data = item.get("result_data")
            if not is_evidence_dict(result_data):
                raise ValueError(f"training row {match_id} result_data must be an object")
            finality = result_data.get("result_finality")
            observation_time = result_data.get("observation_time_evidence")
            if (
                not is_evidence_dict(finality)
                or finality.get("status") != "final"
                or finality.get("source_record_id") != source_record_id
                or not is_evidence_dict(observation_time)
                or observation_time.get("status") != "verified"
                or observation_time.get("basis") != "application_capture_clock"
                or _timestamp(observation_time.get("recorded_at"), "observation capture time") != observed_at
            ):
                raise ValueError(f"training row {match_id} target result proof is incomplete")
            try:
                home_goals = int(result_data["home_goals"])
                away_goals = int(result_data["away_goals"])
            except (KeyError, TypeError, ValueError, OverflowError):
                raise ValueError(f"training row {match_id} target score is invalid") from None
            if home_goals < 0 or away_goals < 0:
                raise ValueError(f"training row {match_id} target score is invalid")
            evidence_values = finality.get("evidence_values")
            if evidence_values != {"home_goals": home_goals, "away_goals": away_goals}:
                raise ValueError(f"training row {match_id} finality does not substantiate its score")
            source_evidence = item.get("source_evidence")
            if not is_evidence_dict(source_evidence):
                raise ValueError(f"training row {match_id} label source evidence is missing")
            row_evidence = label_row_evidence_by_source.get(source_record_id)
            if not is_evidence_dict(row_evidence):
                raise ValueError(f"training row {match_id} label source lacks target metadata row evidence")
            revision_evidence = source_evidence.get("revision_evidence")
            if (
                not is_evidence_dict(revision_evidence)
                or revision_evidence.get("validation_status") not in {"validated", "unavailable"}
            ):
                raise ValueError(f"training row {match_id} label source has invalid revision evidence")
            if source_evidence.get("availability_status") != "verified":
                raise ValueError(f"training row {match_id} label source availability is not verified")
            if (
                source_evidence.get("source_snapshot_id") != row_evidence.get("snapshot_id")
                or source_evidence.get("source_snapshot_sha256") != row_evidence.get("snapshot_sha256")
                or source_evidence.get("snapshot_row_identity") != row_evidence.get("snapshot_row_identity")
                or source_evidence.get("row_content_sha256") != row_evidence.get("row_content_sha256")
                or row_evidence.get("availability_status") != "verified"
                or _timestamp(row_evidence.get("source_available_at"), "label metadata source available_at")
                != _timestamp(source_evidence.get("source_available_at"), "label source available_at")
            ):
                raise ValueError(f"training row {match_id} label source row identity does not match metadata evidence")
            if (
                finality.get("snapshot_row_identity") != source_evidence.get("snapshot_row_identity")
                or finality.get("row_content_sha256") != source_evidence.get("row_content_sha256")
            ):
                raise ValueError(f"training row {match_id} finality proof does not match the label source row")
            if source_evidence.get("availability_basis") not in {
                "verified_access", "first_observed", "snapshot"
            }:
                raise ValueError(f"training row {match_id} label source availability basis is invalid")
            available_at = _timestamp(source_evidence.get("source_available_at"), "label source available_at")
            if available_at > label_cutoff:
                raise ValueError(f"training row {match_id} label source was unavailable at label cutoff")
            if available_at < event_time:
                raise ValueError(f"training row {match_id} label source predates the target event")
            scores.add((home_goals, away_goals))
            try:
                market_outcomes.add(market_contract.result_outcome(_market_result_values(result_data)))
            except MarketContractError:
                raise ValueError(f"training row {match_id} lacks required target fields for market {market_key}") from None
        if len(observed_ids) != len(set(observed_ids)) or len(scores) != 1 or len(market_outcomes) != 1:
            raise ValueError(f"training row {match_id} has duplicate or conflicting label evidence")
        if set(source_record_ids) != set(item["source_record_id"] for item in observations):
            raise ValueError(f"training row {match_id} label source evidence does not correspond")
        expected_label = market_contract.encode_outcome(next(iter(market_outcomes)))
        if int(row["label_value"]) != expected_label:
            raise ValueError(f"training row {match_id} label does not match its result evidence")

        feature_values = _feature_values(row)
        identity = _training_example_identity(
            match_id=match_id,
            prediction_cutoff=cutoff.isoformat(),
            scheduled_event_time=event_time.isoformat(),
            feature_version=str(row["feature_version"]),
            schema_version=str(row["schema_version"]),
            feature_generation_version=str(row["feature_generation_version"]),
            sport_code=sport_code,
            market_identity_sha256=market_identity.identity_sha256,
            feature_values=feature_values,
            source_data_reference=source_reference,
            label_evidence=label_evidence,
        )
        if row["training_example_sha256"] != _json_sha256(identity):
            raise ValueError(f"training row {match_id} training evidence hash mismatch")
        validated_rows.append({**row.to_dict(), **feature_values, "label_value": int(row["label_value"])})

    return pd.DataFrame(validated_rows).sort_values(
        ["match_date_utc", "match_id"], kind="mergesort"
    ).reset_index(drop=True)


def build_as_of_training_dataset_from_database(
    out_path: Path,
    *,
    prediction_cutoffs: Mapping[Any, datetime | str],
    label_cutoff: datetime | str,
    feature_version: str,
    schema_version: str,
    feature_generation_version: str,
    market_key: str = "market_1_ou_25",
    handicap_line: float | None = None,
    database_url: str | None = None,
    league: str | None = None,
    season: str | None = None,
) -> pd.DataFrame:
    """Build a strict training artifact using one read session for features and labels."""
    factory = create_session_factory(database_url)
    try:
        with factory() as session:
            repository = MatchRepository(session)
            targets: list[Match] = []
            offset = 0
            while True:
                batch = repository.list(
                    league=league,
                    season=season,
                    limit=500,
                    offset=offset,
                )
                targets.extend(batch)
                if len(batch) < 500:
                    break
                offset += len(batch)
            if not targets:
                raise ValueError("no target matches found in the database")
            selector = AsOfSelectionService(AsOfSelectionRepository(session))
            dataset = build_as_of_training_dataset(
                targets,
                as_of_selector=selector,
                prediction_cutoffs=prediction_cutoffs,
                label_cutoff=label_cutoff,
                feature_version=feature_version,
                schema_version=schema_version,
                feature_generation_version=feature_generation_version,
                market_key=market_key,
                handicap_line=handicap_line,
            )
            out_path.parent.mkdir(parents=True, exist_ok=True)
            parquet_buffer = BytesIO()
            dataset.to_parquet(parquet_buffer, index=False)
            write_immutable_bytes(out_path, parquet_buffer.getvalue())
            return dataset
    finally:
        factory.kw["bind"].dispose()
