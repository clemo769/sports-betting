from datetime import datetime
from decimal import Decimal
from typing import Any
from uuid import UUID

from sqlalchemy import (
    and_,
    CheckConstraint,
    CHAR,
    DateTime,
    ForeignKey,
    ForeignKeyConstraint,
    Index,
    Numeric,
    Text,
    UniqueConstraint,
    text,
)
from sqlalchemy.dialects.postgresql import JSONB, UUID as PostgreSQLUUID
from sqlalchemy.orm import Mapped, mapped_column, relationship

from src.db.base import Base
from src.source_evidence import legacy_source_id_from_reference
from src.temporal import AVAILABILITY_BASIS_VALUES, PREDICTION_MODE_VALUES


_PREDICTION_MODE_SQL_VALUES = ", ".join(repr(value) for value in PREDICTION_MODE_VALUES)
_AVAILABILITY_BASIS_SQL_VALUES = ", ".join(repr(value) for value in AVAILABILITY_BASIS_VALUES)


class Match(Base):
    __tablename__ = "match"
    __table_args__ = (
        CheckConstraint("btrim(sport) <> ''", name="ck_match_sport_nonempty"),
        CheckConstraint("btrim(league) <> ''", name="ck_match_league_nonempty"),
        CheckConstraint("btrim(season) <> ''", name="ck_match_season_nonempty"),
        CheckConstraint("btrim(home_team) <> ''", name="ck_match_home_team_nonempty"),
        CheckConstraint("btrim(away_team) <> ''", name="ck_match_away_team_nonempty"),
        CheckConstraint("home_team <> away_team", name="ck_match_distinct_teams"),
        UniqueConstraint("match_id", "sport", name="uq_match_id_sport"),
        CheckConstraint(
            "actual_start_at IS NULL OR completed_at IS NULL OR actual_start_at <= completed_at",
            name="ck_match_actual_start_before_completion",
        ),
        CheckConstraint("status IN ('scheduled', 'completed', 'cancelled')", name="ck_match_status"),
        CheckConstraint("updated_at >= created_at", name="ck_match_updated_after_created"),
        Index("ix_match_competition_event_time", "sport", "league", "season", "event_time"),
        Index("ix_match_event_time", "event_time"),
        Index("ix_match_status_event_time", "status", "event_time"),
    )

    match_id: Mapped[UUID] = mapped_column(PostgreSQLUUID(as_uuid=True), primary_key=True)
    sport: Mapped[str] = mapped_column(Text, nullable=False)
    league: Mapped[str] = mapped_column(Text, nullable=False)
    season: Mapped[str] = mapped_column(Text, nullable=False)
    home_team: Mapped[str] = mapped_column(Text, nullable=False)
    away_team: Mapped[str] = mapped_column(Text, nullable=False)
    event_time: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)
    actual_start_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    completed_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    status: Mapped[str] = mapped_column(Text, nullable=False)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False, server_default=text("CURRENT_TIMESTAMP"))
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False, server_default=text("CURRENT_TIMESTAMP"))

    source_records: Mapped[list["SourceRecord"]] = relationship(back_populates="match")
    feature_sets: Mapped[list["FeatureSet"]] = relationship(back_populates="match")
    predictions: Mapped[list["Prediction"]] = relationship(back_populates="match", foreign_keys="Prediction.match_id")
    result_observations: Mapped[list["ResultObservation"]] = relationship(back_populates="match")


class SourceRecord(Base):
    __tablename__ = "source_record"
    __table_args__ = (
        UniqueConstraint("source", "source_id", "source_revision", name="uq_source_record_identity_revision"),
        UniqueConstraint("source_record_id", "match_id", name="uq_source_record_id_match"),
        CheckConstraint("btrim(source) <> ''", name="ck_source_record_source_nonempty"),
        CheckConstraint("btrim(source_id) <> ''", name="ck_source_record_source_id_nonempty"),
        CheckConstraint("source_revision >= 1", name="ck_source_record_revision_positive"),
        CheckConstraint("source_available_ts IS NULL OR source_available_ts <= ingest_ts", name="ck_source_record_available_before_ingest"),
        CheckConstraint("first_observed_at IS NULL OR first_observed_at <= ingest_ts", name="ck_source_record_first_observed_before_ingest"),
        CheckConstraint(
            "availability_basis IS NULL OR "
            f"availability_basis IN ({_AVAILABILITY_BASIS_SQL_VALUES})",
            name="ck_source_record_availability_basis",
        ),
        CheckConstraint("availability_basis IS DISTINCT FROM 'provider_publication' OR source_available_ts IS NULL", name="ck_source_record_publication_not_accessibility"),
        CheckConstraint(
            "availability_basis IS DISTINCT FROM 'first_observed' OR "
            "(first_observed_at IS NOT NULL AND source_available_ts IS NOT NULL AND first_observed_at = source_available_ts)",
            name="ck_source_record_first_observed_basis_consistent",
        ),
        CheckConstraint(
            "availability_basis IS DISTINCT FROM 'snapshot' OR "
            "(snapshot_available_at IS NOT NULL AND source_available_ts IS NOT NULL AND snapshot_available_at = source_available_ts)",
            name="ck_source_record_snapshot_basis_consistent",
        ),
        CheckConstraint("availability_basis IS DISTINCT FROM 'verified_access' OR source_available_ts IS NOT NULL", name="ck_source_record_verified_access_basis_consistent"),
        CheckConstraint("original_filename IS NULL OR btrim(original_filename) <> ''", name="ck_source_record_filename_nonempty"),
        CheckConstraint("parser_version IS NULL OR btrim(parser_version) <> ''", name="ck_source_record_parser_version_nonempty"),
        ForeignKeyConstraint(["match_id"], ["match.match_id"], name="fk_source_record_match_id_match"),
        Index("ix_source_record_match_id", "match_id"),
        Index("ix_source_record_source_event_ts", "source", "source_event_ts"),
        Index("ix_source_record_source_available_ts", "source_available_ts", postgresql_where=text("source_available_ts IS NOT NULL")),
        Index("ix_source_record_ingest_ts", "ingest_ts"),
    )

    source_record_id: Mapped[UUID] = mapped_column(PostgreSQLUUID(as_uuid=True), primary_key=True)
    source: Mapped[str] = mapped_column(Text, nullable=False)
    _source_id: Mapped[str] = mapped_column("source_id", Text, nullable=False)
    source_revision: Mapped[int] = mapped_column(nullable=False, server_default="1")
    match_id: Mapped[UUID | None] = mapped_column(PostgreSQLUUID(as_uuid=True))
    source_event_ts: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    source_available_ts: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    source_published_ts: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    first_observed_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    snapshot_available_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    availability_basis: Mapped[str | None] = mapped_column(Text)
    source_available_ref: Mapped[str | None] = mapped_column(Text)
    ingest_ts: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)
    raw_reference: Mapped[str | None] = mapped_column(Text)
    original_filename: Mapped[str | None] = mapped_column(Text)
    parser_version: Mapped[str | None] = mapped_column(Text)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False, server_default=text("CURRENT_TIMESTAMP"))

    match: Mapped[Match | None] = relationship(back_populates="source_records")
    result_observations: Mapped[list["ResultObservation"]] = relationship(back_populates="source_record", foreign_keys="ResultObservation.source_record_id")

    @property
    def source_id(self) -> str:
        return legacy_source_id_from_reference(self.raw_reference) or self._source_id

    @source_id.setter
    def source_id(self, value: str) -> None:
        self._source_id = value


class FeatureSet(Base):
    __tablename__ = "feature_set"
    __table_args__ = (
        CheckConstraint("btrim(feature_version) <> ''", name="ck_feature_set_version_nonempty"),
        CheckConstraint(
            "btrim(feature_generation_version) <> ''",
            name="ck_feature_set_generation_version_nonempty",
        ),
        CheckConstraint("btrim(schema_version) <> ''", name="ck_feature_set_schema_version_nonempty"),
        CheckConstraint(
            "jsonb_typeof(source_data_reference) = 'object'",
            name="ck_feature_set_source_reference_object",
        ),
        CheckConstraint(
            "jsonb_typeof(source_data_reference->'snapshot_id') = 'string'",
            name="ck_feature_set_snapshot_id_string",
        ),
        CheckConstraint(
            "btrim(source_data_reference->>'snapshot_id') <> ''",
            name="ck_feature_set_snapshot_id_nonempty",
        ),
        CheckConstraint(
            "jsonb_typeof(source_data_reference->'source_record_ids') = 'array'",
            name="ck_feature_set_source_record_ids_array",
        ),
        CheckConstraint(
            "jsonb_typeof(feature_payload) = 'object'",
            name="ck_feature_set_payload_object",
        ),
        CheckConstraint(
            "prediction_mode IS NULL OR "
            f"prediction_mode IN ({_PREDICTION_MODE_SQL_VALUES})",
            name="ck_feature_set_prediction_mode",
        ),
        CheckConstraint(
            "prediction_mode IS DISTINCT FROM 'STRICT_PRE_MATCH' OR "
            "(scheduled_event_time_at_cutoff IS NOT NULL "
            "AND prediction_cutoff < scheduled_event_time_at_cutoff)",
            name="ck_feature_set_strict_cutoff_before_event",
        ),
        CheckConstraint(
            "artifact_content_hash IS NULL OR "
            "(char_length(btrim(artifact_content_hash)) = 64 "
            "AND btrim(artifact_content_hash) ~ '^[0-9a-f]{64}$')",
            name="ck_feature_set_artifact_sha256",
        ),
        Index(
            "ix_feature_set_match_cutoff",
            "match_id",
            text("prediction_cutoff DESC"),
        ),
        Index(
            "uq_feature_set_strict_content_identity",
            "match_id",
            "prediction_cutoff",
            "artifact_content_hash",
            unique=True,
            postgresql_where=text(
                "prediction_mode = 'STRICT_PRE_MATCH' "
                "AND artifact_content_hash IS NOT NULL"
            ),
        ),
        Index(
            "ix_feature_set_strict_match_cutoff",
            "match_id",
            text("prediction_cutoff DESC"),
            text("created_at DESC"),
            postgresql_where=text("prediction_mode = 'STRICT_PRE_MATCH'"),
        ),
        Index("ix_feature_set_version_schema", "feature_version", "schema_version"),
        Index("ix_feature_set_created_at", "created_at"),
    )

    feature_set_id: Mapped[UUID] = mapped_column(PostgreSQLUUID(as_uuid=True), primary_key=True)
    match_id: Mapped[UUID] = mapped_column(
        PostgreSQLUUID(as_uuid=True),
        ForeignKey("match.match_id", name="fk_feature_set_match_id_match"),
        nullable=False,
    )
    prediction_cutoff: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)
    feature_version: Mapped[str] = mapped_column(Text, nullable=False)
    feature_generation_version: Mapped[str] = mapped_column(Text, nullable=False)
    source_data_reference: Mapped[dict[str, Any]] = mapped_column(JSONB, nullable=False)
    schema_version: Mapped[str] = mapped_column(Text, nullable=False)
    feature_payload: Mapped[dict[str, Any]] = mapped_column(JSONB, nullable=False)
    prediction_mode: Mapped[str | None] = mapped_column(Text)
    scheduled_event_time_at_cutoff: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    artifact_content_hash: Mapped[str | None] = mapped_column(CHAR(64))
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, server_default=text("CURRENT_TIMESTAMP")
    )

    match: Mapped[Match] = relationship(back_populates="feature_sets")
    predictions: Mapped[list["Prediction"]] = relationship(back_populates="feature_set")


class MarketDefinition(Base):
    __tablename__ = "market_definition"
    __table_args__ = (
        CheckConstraint("btrim(sport_code) <> ''", name="ck_market_definition_sport_nonempty"),
        CheckConstraint("btrim(market_code) <> ''", name="ck_market_definition_code_nonempty"),
        CheckConstraint(
            "btrim(identity_spec_version) <> ''",
            name="ck_market_definition_spec_version_nonempty",
        ),
        CheckConstraint(
            "identity_sha256 ~ '^[0-9a-f]{64}$'",
            name="ck_market_definition_identity_sha256",
        ),
        CheckConstraint(
            "jsonb_typeof(canonical_variant) IN ('array', 'object')",
            name="ck_market_definition_variant_json",
        ),
        UniqueConstraint(
            "sport_code", "market_code", "identity_spec_version", "canonical_variant",
            name="uq_market_definition_canonical_identity",
        ),
        UniqueConstraint(
            "identity_sha256", "sport_code", name="uq_market_definition_identity_sport"
        ),
        Index("ix_market_definition_sport_code", "sport_code"),
        Index("ix_market_definition_market_code", "market_code"),
    )

    identity_sha256: Mapped[str] = mapped_column(CHAR(64), primary_key=True)
    sport_code: Mapped[str] = mapped_column(Text, nullable=False)
    market_code: Mapped[str] = mapped_column(Text, nullable=False)
    identity_spec_version: Mapped[str] = mapped_column(Text, nullable=False)
    canonical_variant: Mapped[Any] = mapped_column(JSONB, nullable=False)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, server_default=text("CURRENT_TIMESTAMP")
    )


class ModelFamily(Base):
    __tablename__ = "model_family"
    __table_args__ = (
        ForeignKeyConstraint(
            ["market_identity_sha256"],
            ["market_definition.identity_sha256"],
            name="fk_model_family_market_identity_market_definition",
        ),
        UniqueConstraint("model_id", "market_identity_sha256", name="uq_model_family_id_market"),
        CheckConstraint(
            "identity_status IN ('verified', 'unknown')",
            name="ck_model_family_identity_status",
        ),
        CheckConstraint(
            "(identity_status = 'verified' AND market_identity_sha256 IS NOT NULL) OR "
            "(identity_status = 'unknown' AND market_identity_sha256 IS NULL)",
            name="ck_model_family_identity_status_consistent",
        ),
        Index("ix_model_family_market_identity", "market_identity_sha256"),
    )

    model_id: Mapped[UUID] = mapped_column(PostgreSQLUUID(as_uuid=True), primary_key=True)
    market_identity_sha256: Mapped[str | None] = mapped_column(CHAR(64))
    identity_status: Mapped[str] = mapped_column(Text, nullable=False, server_default="unknown")
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, server_default=text("CURRENT_TIMESTAMP")
    )

    model_versions: Mapped[list["ModelVersion"]] = relationship(
        back_populates="model_family", foreign_keys="ModelVersion.model_id"
    )


class ModelVersion(Base):
    __tablename__ = "model"
    __table_args__ = (
        CheckConstraint("btrim(model_version) <> ''", name="ck_model_version_nonempty"),
        CheckConstraint("btrim(model_type) <> ''", name="ck_model_type_nonempty"),
        CheckConstraint("btrim(feature_version) <> ''", name="ck_model_feature_version_nonempty"),
        CheckConstraint("btrim(artifact_reference) <> ''", name="ck_model_artifact_reference_nonempty"),
        CheckConstraint(
            "jsonb_typeof(training_data_reference) = 'object'",
            name="ck_model_training_reference_object",
        ),
        CheckConstraint(
            "configuration_reference IS NULL OR jsonb_typeof(configuration_reference) = 'object'",
            name="ck_model_configuration_reference_object",
        ),
        CheckConstraint(
            "feature_schema_version IS NULL OR btrim(feature_schema_version) <> ''",
            name="ck_model_feature_schema_version_nonempty",
        ),
        CheckConstraint(
            "artifact_content_hash IS NULL OR "
            "(char_length(btrim(artifact_content_hash)) = 64 "
            "AND btrim(artifact_content_hash) ~ '^[0-9a-f]{64}$')",
            name="ck_model_artifact_sha256",
        ),
        CheckConstraint(
            "evaluation_status IN ('unevaluated', 'passed', 'failed', 'retired')",
            name="ck_model_evaluation_status",
        ),
        UniqueConstraint(
            "model_id", "model_version", "market_identity_sha256",
            name="uq_model_version_identity_market",
        ),
        ForeignKeyConstraint(
            ["training_run_id"],
            ["training_run.training_run_id"],
            name="fk_model_training_run_id_training_run",
        ),
        ForeignKeyConstraint(
            ["model_id"], ["model_family.model_id"],
            name="fk_model_family_id_model_family",
        ),
        ForeignKeyConstraint(
            ["model_id", "market_identity_sha256"],
            ["model_family.model_id", "model_family.market_identity_sha256"],
            name="fk_model_version_family_market_identity",
        ),
        ForeignKeyConstraint(
            ["training_run_id", "market_identity_sha256"],
            ["training_run.training_run_id", "training_run.market_identity_sha256"],
            name="fk_model_version_training_run_market_identity",
        ),
        Index("ix_model_family_created_at", "model_id", text("created_at DESC")),
        Index("ix_model_feature_evaluation_status", "feature_version", "evaluation_status"),
        Index("ix_model_training_run_id", "training_run_id"),
        Index("ix_model_market_identity", "market_identity_sha256"),
        CheckConstraint(
            "market_identity_status IN ('verified', 'unknown')",
            name="ck_model_market_identity_status",
        ),
        CheckConstraint(
            "(market_identity_status = 'verified' AND market_identity_sha256 IS NOT NULL) OR "
            "(market_identity_status = 'unknown' AND market_identity_sha256 IS NULL)",
            name="ck_model_market_identity_status_consistent",
        ),
    )

    model_id: Mapped[UUID] = mapped_column(PostgreSQLUUID(as_uuid=True), primary_key=True)
    model_version: Mapped[str] = mapped_column(Text, primary_key=True)
    model_type: Mapped[str] = mapped_column(Text, nullable=False)
    feature_version: Mapped[str] = mapped_column(Text, nullable=False)
    market_identity_sha256: Mapped[str | None] = mapped_column(CHAR(64))
    market_identity_status: Mapped[str] = mapped_column(Text, nullable=False, server_default="unknown")
    training_run_id: Mapped[UUID] = mapped_column(PostgreSQLUUID(as_uuid=True), nullable=False)
    training_data_reference: Mapped[dict[str, Any]] = mapped_column(JSONB, nullable=False)
    artifact_reference: Mapped[str] = mapped_column(Text, nullable=False)
    feature_schema_version: Mapped[str | None] = mapped_column(Text)
    artifact_content_hash: Mapped[str | None] = mapped_column(CHAR(64))
    configuration_reference: Mapped[dict[str, Any] | None] = mapped_column(JSONB)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, server_default=text("CURRENT_TIMESTAMP")
    )
    evaluation_status: Mapped[str] = mapped_column(Text, nullable=False)

    predictions: Mapped[list["Prediction"]] = relationship(back_populates="model_version_record")
    training_run: Mapped["TrainingRun"] = relationship(
        back_populates="model_versions", foreign_keys=[training_run_id]
    )
    model_family: Mapped[ModelFamily] = relationship(
        back_populates="model_versions", foreign_keys=[model_id]
    )
    evaluations: Mapped[list["ModelEvaluation"]] = relationship(
        back_populates="model_version_record"
    )


class Prediction(Base):
    __tablename__ = "prediction"
    __table_args__ = (
        ForeignKeyConstraint(
            ["model_id", "model_version"],
            ["model.model_id", "model.model_version"],
            name="fk_prediction_model_version_model",
        ),
        CheckConstraint("btrim(feature_version) <> ''", name="ck_prediction_feature_version_nonempty"),
        CheckConstraint("btrim(prediction) <> ''", name="ck_prediction_value_nonempty"),
        CheckConstraint(
            "jsonb_typeof(probabilities) = 'object'",
            name="ck_prediction_probabilities_object",
        ),
        CheckConstraint(
            "confidence IS NULL OR (confidence >= 0 AND confidence <= 1)",
            name="ck_prediction_confidence_range",
        ),
        CheckConstraint(
            "status IN ('generated', 'superseded', 'invalid', 'published')",
            name="ck_prediction_status",
        ),
        CheckConstraint(
            "prediction_mode IS NULL OR "
            f"prediction_mode IN ({_PREDICTION_MODE_SQL_VALUES})",
            name="ck_prediction_prediction_mode",
        ),
        ForeignKeyConstraint(
            ["match_id", "sport_code"],
            ["match.match_id", "match.sport"],
            name="fk_prediction_match_sport",
        ),
        ForeignKeyConstraint(
            ["market_identity_sha256", "sport_code"],
            ["market_definition.identity_sha256", "market_definition.sport_code"],
            name="fk_prediction_market_sport",
        ),
        ForeignKeyConstraint(
            ["model_id", "market_identity_sha256"],
            ["model_family.model_id", "model_family.market_identity_sha256"],
            name="fk_prediction_model_market_identity",
        ),
        CheckConstraint(
            "market_identity_status IN ('verified', 'unknown')",
            name="ck_prediction_market_identity_status",
        ),
        CheckConstraint(
            "(market_identity_status = 'verified' AND market_identity_sha256 IS NOT NULL AND sport_code IS NOT NULL) OR "
            "(market_identity_status = 'unknown' AND market_identity_sha256 IS NULL AND sport_code IS NULL)",
            name="ck_prediction_market_identity_status_consistent",
        ),
        Index(
            "ix_prediction_match_predicted_at",
            "match_id",
            text("predicted_at DESC"),
        ),
        Index(
            "ix_prediction_model_version_predicted_at",
            "model_id",
            "model_version",
            text("predicted_at DESC"),
        ),
        Index("ix_prediction_cutoff", "prediction_cutoff"),
        Index(
            "ix_prediction_sport_market_predicted_at",
            "sport_code",
            "market_identity_sha256",
            text("predicted_at DESC"),
        ),
        Index("ix_prediction_status_predicted_at", "status", text("predicted_at DESC")),
    )

    prediction_id: Mapped[UUID] = mapped_column(PostgreSQLUUID(as_uuid=True), primary_key=True)
    match_id: Mapped[UUID] = mapped_column(
        PostgreSQLUUID(as_uuid=True),
        ForeignKey("match.match_id", name="fk_prediction_match_id_match"),
        nullable=False,
    )
    feature_set_id: Mapped[UUID] = mapped_column(
        PostgreSQLUUID(as_uuid=True),
        ForeignKey("feature_set.feature_set_id", name="fk_prediction_feature_set_id_feature_set"),
        nullable=False,
    )
    model_id: Mapped[UUID] = mapped_column(PostgreSQLUUID(as_uuid=True), nullable=False)
    model_version: Mapped[str] = mapped_column(Text, nullable=False)
    feature_version: Mapped[str] = mapped_column(Text, nullable=False)
    sport_code: Mapped[str | None] = mapped_column(Text)
    market_identity_sha256: Mapped[str | None] = mapped_column(CHAR(64))
    market_identity_status: Mapped[str] = mapped_column(Text, nullable=False, server_default="unknown")
    prediction_cutoff: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)
    predicted_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)
    prediction: Mapped[str] = mapped_column(Text, nullable=False)
    probabilities: Mapped[dict[str, Any]] = mapped_column(JSONB, nullable=False)
    confidence: Mapped[Decimal | None] = mapped_column(Numeric)
    status: Mapped[str] = mapped_column(Text, nullable=False)
    prediction_mode: Mapped[str | None] = mapped_column(Text)

    match: Mapped[Match] = relationship(
        back_populates="predictions", foreign_keys=[match_id]
    )
    feature_set: Mapped[FeatureSet] = relationship(back_populates="predictions")
    model_version_record: Mapped[ModelVersion] = relationship(back_populates="predictions")


class ResultObservation(Base):
    __tablename__ = "result_observation"
    __table_args__ = (
        ForeignKeyConstraint(
            ["source_record_id", "match_id"],
            ["source_record.source_record_id", "source_record.match_id"],
            name="fk_result_observation_source_record_same_match",
        ),
        UniqueConstraint(
            "result_observation_id", "match_id", name="uq_result_observation_id_match"
        ),
        ForeignKeyConstraint(
            ["supersedes_observation_id", "match_id"],
            ["result_observation.result_observation_id", "result_observation.match_id"],
            name="fk_result_observation_supersedes_same_match",
        ),
        CheckConstraint(
            "supersedes_observation_id IS NULL OR "
            "supersedes_observation_id <> result_observation_id",
            name="ck_result_observation_not_self_superseding",
        ),
        CheckConstraint(
            "observation_status IN ('observed', 'superseded', 'disputed', 'resolved')",
            name="ck_result_observation_status",
        ),
        CheckConstraint(
            "jsonb_typeof(result_data) = 'object'",
            name="ck_result_observation_result_data_object",
        ),
        CheckConstraint(
            "observation_status NOT IN ('superseded', 'disputed', 'resolved') "
            "OR (resolution_reason IS NOT NULL AND btrim(resolution_reason) <> '')",
            name="ck_result_observation_resolution_reason_required",
        ),
        CheckConstraint(
            "observation_status <> 'resolved' "
            "OR (resolved_at IS NOT NULL AND resolved_by IS NOT NULL "
            "AND btrim(resolved_by) <> '')",
            name="ck_result_observation_resolved_metadata_required",
        ),
        Index(
            "ix_result_observation_match_observed_at",
            "match_id",
            text("observed_at DESC"),
        ),
        Index("ix_result_observation_source_record_id", "source_record_id"),
        Index(
            "ix_result_observation_status_observed_at",
            "observation_status",
            text("observed_at DESC"),
        ),
        Index("ix_result_observation_supersedes_id", "supersedes_observation_id"),
    )

    result_observation_id: Mapped[UUID] = mapped_column(PostgreSQLUUID(as_uuid=True), primary_key=True)
    match_id: Mapped[UUID] = mapped_column(
        PostgreSQLUUID(as_uuid=True),
        ForeignKey("match.match_id", name="fk_result_observation_match_id_match"),
        nullable=False,
    )
    source_record_id: Mapped[UUID | None] = mapped_column(
        PostgreSQLUUID(as_uuid=True),
        ForeignKey(
            "source_record.source_record_id",
            name="fk_result_observation_source_record_id_source_record",
        ),
    )
    result_data: Mapped[dict[str, Any]] = mapped_column(JSONB, nullable=False)
    observed_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)
    observation_status: Mapped[str] = mapped_column(Text, nullable=False)
    supersedes_observation_id: Mapped[UUID | None] = mapped_column(
        PostgreSQLUUID(as_uuid=True),
        ForeignKey(
            "result_observation.result_observation_id",
            name="fk_result_observation_supersedes_observation",
        ),
    )
    resolution_reason: Mapped[str | None] = mapped_column(Text)
    resolved_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    resolved_by: Mapped[str | None] = mapped_column(Text)

    match: Mapped[Match] = relationship(back_populates="result_observations")
    source_record: Mapped[SourceRecord | None] = relationship(
        back_populates="result_observations", foreign_keys=[source_record_id]
    )
    supersedes_observation: Mapped["ResultObservation | None"] = relationship(
        remote_side=[result_observation_id],
        foreign_keys=[supersedes_observation_id],
        back_populates="superseding_observations",
    )
    superseding_observations: Mapped[list["ResultObservation"]] = relationship(
        foreign_keys=[supersedes_observation_id],
        back_populates="supersedes_observation",
    )


class TrainingRun(Base):
    __tablename__ = "training_run"
    __table_args__ = (
        CheckConstraint(
            "dataset_sha256 IS NULL OR (char_length(btrim(dataset_sha256)) = 64 "
            "AND btrim(dataset_sha256) ~ '^[0-9a-f]{64}$')",
            name="ck_training_run_dataset_sha256",
        ),
        CheckConstraint(
            "configuration_sha256 IS NULL OR (char_length(btrim(configuration_sha256)) = 64 "
            "AND btrim(configuration_sha256) ~ '^[0-9a-f]{64}$')",
            name="ck_training_run_configuration_sha256",
        ),
        CheckConstraint(
            "status IN ('completed', 'legacy_unverified')",
            name="ck_training_run_status",
        ),
        ForeignKeyConstraint(
            ["market_identity_sha256"],
            ["market_definition.identity_sha256"],
            name="fk_training_run_market_identity_market_definition",
        ),
        UniqueConstraint(
            "training_run_id", "market_identity_sha256",
            name="uq_training_run_id_market_identity",
        ),
        CheckConstraint(
            "identity_status IN ('verified', 'unknown')",
            name="ck_training_run_identity_status",
        ),
        CheckConstraint(
            "(identity_status = 'verified' AND market_identity_sha256 IS NOT NULL) OR "
            "(identity_status = 'unknown' AND market_identity_sha256 IS NULL)",
            name="ck_training_run_identity_status_consistent",
        ),
        CheckConstraint(
            "finished_at IS NULL OR started_at IS NULL OR finished_at >= started_at",
            name="ck_training_run_finished_after_started",
        ),
        Index("ix_training_run_dataset_sha256", "dataset_sha256"),
        Index("ix_training_run_market_identity", "market_identity_sha256"),
    )

    training_run_id: Mapped[UUID] = mapped_column(PostgreSQLUUID(as_uuid=True), primary_key=True)
    market_identity_sha256: Mapped[str | None] = mapped_column(CHAR(64))
    identity_status: Mapped[str] = mapped_column(Text, nullable=False, server_default="unknown")
    dataset_sha256: Mapped[str | None] = mapped_column(CHAR(64))
    dataset_uri: Mapped[str | None] = mapped_column(Text)
    training_data_reference: Mapped[dict[str, Any]] = mapped_column(JSONB, nullable=False)
    configuration_reference: Mapped[dict[str, Any] | None] = mapped_column(JSONB)
    configuration_sha256: Mapped[str | None] = mapped_column(CHAR(64))
    status: Mapped[str] = mapped_column(Text, nullable=False)
    started_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    finished_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, server_default=text("CURRENT_TIMESTAMP")
    )

    model_versions: Mapped[list[ModelVersion]] = relationship(
        back_populates="training_run", foreign_keys="ModelVersion.training_run_id"
    )


class ModelEvaluation(Base):
    __tablename__ = "model_evaluation"
    __table_args__ = (
        ForeignKeyConstraint(
            ["model_id", "model_version"],
            ["model.model_id", "model.model_version"],
            name="fk_model_evaluation_model_version_model",
        ),
        ForeignKeyConstraint(
            ["training_run_id"],
            ["training_run.training_run_id"],
            name="fk_model_evaluation_training_run_id_training_run",
        ),
        ForeignKeyConstraint(
            ["market_identity_sha256"],
            ["market_definition.identity_sha256"],
            name="fk_model_evaluation_market_definition",
        ),
        ForeignKeyConstraint(
            ["model_id", "market_identity_sha256"],
            ["model_family.model_id", "model_family.market_identity_sha256"],
            name="fk_model_evaluation_family_market_identity",
        ),
        ForeignKeyConstraint(
            ["training_run_id", "market_identity_sha256"],
            ["training_run.training_run_id", "training_run.market_identity_sha256"],
            name="fk_model_evaluation_run_market_identity",
        ),
        UniqueConstraint(
            "evaluation_id", "model_id", "model_version",
            name="uq_model_evaluation_id_model_version",
        ),
        UniqueConstraint(
            "evaluation_id", "model_id", "model_version", "market_identity_sha256",
            name="uq_model_evaluation_id_version_market",
        ),
        CheckConstraint(
            "artifact_content_hash IS NOT NULL AND char_length(btrim(artifact_content_hash)) = 64 "
            "AND btrim(artifact_content_hash) ~ '^[0-9a-f]{64}$'",
            name="ck_model_evaluation_artifact_sha256",
        ),
        CheckConstraint(
            "training_dataset_sha256 IS NOT NULL AND char_length(btrim(training_dataset_sha256)) = 64 "
            "AND btrim(training_dataset_sha256) ~ '^[0-9a-f]{64}$'",
            name="ck_model_evaluation_training_dataset_sha256",
        ),
        CheckConstraint(
            "evaluation_dataset_sha256 IS NOT NULL AND char_length(btrim(evaluation_dataset_sha256)) = 64 "
            "AND btrim(evaluation_dataset_sha256) ~ '^[0-9a-f]{64}$'",
            name="ck_model_evaluation_dataset_sha256",
        ),
        CheckConstraint(
            "evaluation_period_start <= evaluation_period_end",
            name="ck_model_evaluation_period_order",
        ),
        CheckConstraint(
            "evaluation_status IN ('passed', 'failed')",
            name="ck_model_evaluation_status",
        ),
        CheckConstraint(
            "identity_status IN ('verified', 'unknown')",
            name="ck_model_evaluation_identity_status",
        ),
        CheckConstraint(
            "(identity_status = 'verified' AND market_identity_sha256 IS NOT NULL) OR "
            "(identity_status = 'unknown' AND market_identity_sha256 IS NULL)",
            name="ck_model_evaluation_identity_status_consistent",
        ),
        Index("ix_model_evaluation_model_created_at", "model_id", "model_version", "created_at"),
        Index("ix_model_evaluation_dataset_sha256", "evaluation_dataset_sha256"),
        Index("ix_model_evaluation_market_identity", "market_identity_sha256"),
    )

    evaluation_id: Mapped[UUID] = mapped_column(PostgreSQLUUID(as_uuid=True), primary_key=True)
    model_id: Mapped[UUID] = mapped_column(PostgreSQLUUID(as_uuid=True), nullable=False)
    model_version: Mapped[str] = mapped_column(Text, nullable=False)
    training_run_id: Mapped[UUID] = mapped_column(PostgreSQLUUID(as_uuid=True), nullable=False)
    market_identity_sha256: Mapped[str | None] = mapped_column(CHAR(64))
    identity_status: Mapped[str] = mapped_column(Text, nullable=False, server_default="unknown")
    artifact_content_hash: Mapped[str] = mapped_column(CHAR(64), nullable=False)
    training_dataset_sha256: Mapped[str] = mapped_column(CHAR(64), nullable=False)
    evaluation_dataset_sha256: Mapped[str] = mapped_column(CHAR(64), nullable=False)
    evaluation_data_reference: Mapped[dict[str, Any]] = mapped_column(JSONB, nullable=False)
    evaluation_period_start: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)
    evaluation_period_end: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)
    split_policy: Mapped[dict[str, Any]] = mapped_column(JSONB, nullable=False)
    metrics: Mapped[dict[str, Any]] = mapped_column(JSONB, nullable=False)
    evaluation_configuration: Mapped[dict[str, Any]] = mapped_column(JSONB, nullable=False)
    feature_contracts: Mapped[dict[str, Any]] = mapped_column(JSONB, nullable=False)
    evaluation_status: Mapped[str] = mapped_column(Text, nullable=False)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, server_default=text("CURRENT_TIMESTAMP")
    )

    model_version_record: Mapped[ModelVersion] = relationship(
        back_populates="evaluations", foreign_keys=[model_id, model_version]
    )
    training_run: Mapped[TrainingRun] = relationship(
        foreign_keys=[training_run_id]
    )


class ActiveModel(Base):
    __tablename__ = "active_model"
    __table_args__ = (
        ForeignKeyConstraint(
            ["model_id", "model_version"],
            ["model.model_id", "model.model_version"],
            name="fk_active_model_model_version_model",
        ),
        ForeignKeyConstraint(
            ["evaluation_id", "model_id", "model_version"],
            [
                "model_evaluation.evaluation_id",
                "model_evaluation.model_id",
                "model_evaluation.model_version",
            ],
            name="fk_active_model_evaluation_model_version",
        ),
        ForeignKeyConstraint(
            ["model_id", "market_identity_sha256"],
            ["model_family.model_id", "model_family.market_identity_sha256"],
            name="fk_active_model_family_market_identity",
        ),
        ForeignKeyConstraint(
            ["evaluation_id", "model_id", "model_version", "market_identity_sha256"],
            [
                "model_evaluation.evaluation_id",
                "model_evaluation.model_id",
                "model_evaluation.model_version",
                "model_evaluation.market_identity_sha256",
            ],
            name="fk_active_model_evaluation_market_identity",
        ),
        CheckConstraint(
            "identity_status IN ('verified', 'unknown')",
            name="ck_active_model_identity_status",
        ),
        CheckConstraint(
            "(identity_status = 'verified' AND market_identity_sha256 IS NOT NULL) OR "
            "(identity_status = 'unknown' AND market_identity_sha256 IS NULL)",
            name="ck_active_model_identity_status_consistent",
        ),
        Index(
            "uq_active_model_market_identity",
            "market_identity_sha256",
            unique=True,
            postgresql_where=text("market_identity_sha256 IS NOT NULL AND identity_status = 'verified'"),
        ),
    )

    model_id: Mapped[UUID] = mapped_column(PostgreSQLUUID(as_uuid=True), primary_key=True)
    model_version: Mapped[str] = mapped_column(Text, nullable=False)
    market_identity_sha256: Mapped[str | None] = mapped_column(CHAR(64))
    identity_status: Mapped[str] = mapped_column(Text, nullable=False, server_default="unknown")
    evaluation_id: Mapped[UUID] = mapped_column(PostgreSQLUUID(as_uuid=True), nullable=False)
    activated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)
    activated_by: Mapped[str | None] = mapped_column(Text)
    activation_reason: Mapped[str] = mapped_column(Text, nullable=False)

    model_version_record: Mapped[ModelVersion] = relationship(
        foreign_keys=[model_id, model_version]
    )
    evaluation: Mapped[ModelEvaluation] = relationship(
        primaryjoin=lambda: and_(
            ActiveModel.evaluation_id == ModelEvaluation.evaluation_id,
            ActiveModel.model_id == ModelEvaluation.model_id,
            ActiveModel.model_version == ModelEvaluation.model_version,
        ),
        viewonly=True,
    )


class SourceRegistryEntry(Base):
    __tablename__ = "source_registry_entry"
    __table_args__ = (
        CheckConstraint("btrim(source_key) <> ''", name="ck_source_registry_source_key_nonempty"),
        CheckConstraint("btrim(provider) <> ''", name="ck_source_registry_provider_nonempty"),
        CheckConstraint("btrim(adapter_entrypoint) <> ''", name="ck_source_registry_adapter_nonempty"),
        CheckConstraint("capture_interval_seconds IS NULL OR capture_interval_seconds > 0", name="ck_source_registry_interval_positive"),
        CheckConstraint("jsonb_typeof(coverage) = 'object'", name="ck_source_registry_coverage_object"),
        CheckConstraint("jsonb_typeof(data_types) = 'array'", name="ck_source_registry_data_types_array"),
        CheckConstraint("jsonb_typeof(availability_capabilities) = 'array'", name="ck_source_registry_availability_array"),
        Index("ix_source_registry_enabled", "enabled"),
    )

    source_key: Mapped[str] = mapped_column(Text, primary_key=True)
    provider: Mapped[str] = mapped_column(Text, nullable=False)
    coverage: Mapped[dict[str, Any]] = mapped_column(JSONB, nullable=False)
    data_types: Mapped[list[str]] = mapped_column(JSONB, nullable=False)
    adapter_entrypoint: Mapped[str] = mapped_column(Text, nullable=False)
    reliability_class: Mapped[str] = mapped_column(Text, nullable=False)
    provenance_class: Mapped[str] = mapped_column(Text, nullable=False)
    availability_capabilities: Mapped[list[str]] = mapped_column(JSONB, nullable=False)
    capture_interval_seconds: Mapped[int | None] = mapped_column(nullable=True)
    enabled: Mapped[bool] = mapped_column(nullable=False, server_default=text("true"))
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False, server_default=text("CURRENT_TIMESTAMP"))
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False, server_default=text("CURRENT_TIMESTAMP"))


class CaptureRun(Base):
    __tablename__ = "capture_run"
    __table_args__ = (
        ForeignKeyConstraint(["source_key"], ["source_registry_entry.source_key"], name="fk_capture_run_source_registry"),
        ForeignKeyConstraint(["previous_capture_id"], ["capture_run.capture_id"], name="fk_capture_run_previous_capture"),
        ForeignKeyConstraint(["duplicate_of_capture_id"], ["capture_run.capture_id"], name="fk_capture_run_duplicate_of"),
        CheckConstraint("status IN ('succeeded', 'duplicate', 'failed')", name="ck_capture_run_status"),
        CheckConstraint("record_count >= 0", name="ck_capture_run_record_count_nonnegative"),
        CheckConstraint("snapshot_sha256 IS NULL OR (char_length(snapshot_sha256) = 64 AND snapshot_sha256 ~ '^[0-9a-f]{64}$')", name="ck_capture_run_snapshot_sha256"),
        CheckConstraint("manifest_sha256 IS NULL OR (char_length(manifest_sha256) = 64 AND manifest_sha256 ~ '^[0-9a-f]{64}$')", name="ck_capture_run_manifest_sha256"),
        CheckConstraint("status <> 'failed' OR error IS NOT NULL", name="ck_capture_run_failed_has_error"),
        Index("ix_capture_run_source_captured_at", "source_key", text("capture_observed_at DESC")),
        Index("ix_capture_run_status_captured_at", "status", text("capture_observed_at DESC")),
        Index("ix_capture_run_snapshot_sha256", "snapshot_sha256"),
    )

    capture_id: Mapped[UUID] = mapped_column(PostgreSQLUUID(as_uuid=True), primary_key=True)
    source_key: Mapped[str] = mapped_column(Text, nullable=False)
    status: Mapped[str] = mapped_column(Text, nullable=False)
    capture_observed_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)
    snapshot_sha256: Mapped[str | None] = mapped_column(CHAR(64))
    snapshot_path: Mapped[str | None] = mapped_column(Text)
    manifest_path: Mapped[str | None] = mapped_column(Text)
    manifest_sha256: Mapped[str | None] = mapped_column(CHAR(64))
    record_count: Mapped[int] = mapped_column(nullable=False)
    source_record_ids: Mapped[list[str]] = mapped_column(JSONB, nullable=False, server_default=text("'[]'::jsonb"))
    metadata_json: Mapped[dict[str, Any]] = mapped_column(JSONB, nullable=False, server_default=text("'{}'::jsonb"))
    previous_capture_id: Mapped[UUID | None] = mapped_column(PostgreSQLUUID(as_uuid=True))
    duplicate_of_capture_id: Mapped[UUID | None] = mapped_column(PostgreSQLUUID(as_uuid=True))
    error: Mapped[str | None] = mapped_column(Text)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False, server_default=text("CURRENT_TIMESTAMP"))


class PredictionAttempt(Base):
    __tablename__ = "prediction_attempt"
    __table_args__ = (
        ForeignKeyConstraint(["match_id", "sport_code"], ["match.match_id", "match.sport"], name="fk_prediction_attempt_match_sport"),
        ForeignKeyConstraint(["market_identity_sha256", "sport_code"], ["market_definition.identity_sha256", "market_definition.sport_code"], name="fk_prediction_attempt_market_sport"),
        CheckConstraint("prediction_mode IN ('STRICT_PRE_MATCH', 'RETROSPECTIVE_RESEARCH')", name="ck_prediction_attempt_mode"),
        CheckConstraint("status IN ('qualified', 'unqualified', 'abstained', 'unavailable')", name="ck_prediction_attempt_status"),
        CheckConstraint("attempt_revision >= 1", name="ck_prediction_attempt_revision_positive"),
        CheckConstraint("jsonb_typeof(reasons) = 'array'", name="ck_prediction_attempt_reasons_array"),
        CheckConstraint("jsonb_typeof(uncertainty) = 'object'", name="ck_prediction_attempt_uncertainty_object"),
        CheckConstraint("jsonb_typeof(criteria) = 'object'", name="ck_prediction_attempt_criteria_object"),
        CheckConstraint("status NOT IN ('qualified', 'unqualified') OR prediction_id IS NOT NULL", name="ck_prediction_attempt_valid_decision_has_prediction"),
        CheckConstraint("status NOT IN ('abstained', 'unavailable') OR prediction_id IS NULL", name="ck_prediction_attempt_no_prediction_for_abstention"),
        ForeignKeyConstraint(["prediction_id"], ["prediction.prediction_id"], name="fk_prediction_attempt_prediction"),
        ForeignKeyConstraint(["model_id", "model_version"], ["model.model_id", "model.model_version"], name="fk_prediction_attempt_model_version"),
        UniqueConstraint("match_id", "market_identity_sha256", "prediction_mode", "prediction_cutoff", "attempt_revision", name="uq_prediction_attempt_context_revision"),
        CheckConstraint("(model_id IS NULL AND model_version IS NULL) OR (model_id IS NOT NULL AND model_version IS NOT NULL)", name="ck_prediction_attempt_model_version_pair"),
        Index("ix_prediction_attempt_match_cutoff", "match_id", text("prediction_cutoff DESC")),
        Index("ix_prediction_attempt_market_status", "market_identity_sha256", "status"),
    )

    attempt_id: Mapped[UUID] = mapped_column(PostgreSQLUUID(as_uuid=True), primary_key=True)
    match_id: Mapped[UUID] = mapped_column(PostgreSQLUUID(as_uuid=True), nullable=False)
    sport_code: Mapped[str] = mapped_column(Text, nullable=False)
    market_identity_sha256: Mapped[str] = mapped_column(CHAR(64), nullable=False)
    prediction_mode: Mapped[str] = mapped_column(Text, nullable=False)
    prediction_cutoff: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)
    attempt_revision: Mapped[int] = mapped_column(nullable=False, server_default="1")
    status: Mapped[str] = mapped_column(Text, nullable=False)
    prediction_id: Mapped[UUID | None] = mapped_column(PostgreSQLUUID(as_uuid=True))
    criteria_version: Mapped[str | None] = mapped_column(Text)
    criteria: Mapped[dict[str, Any]] = mapped_column(JSONB, nullable=False)
    reasons: Mapped[list[str]] = mapped_column(JSONB, nullable=False)
    uncertainty: Mapped[dict[str, Any]] = mapped_column(JSONB, nullable=False)
    model_id: Mapped[UUID | None] = mapped_column(PostgreSQLUUID(as_uuid=True))
    model_version: Mapped[str | None] = mapped_column(Text)
    ranking_score: Mapped[Decimal | None] = mapped_column(Numeric)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False, server_default=text("CURRENT_TIMESTAMP"))


class PredictionEvaluation(Base):
    __tablename__ = "prediction_evaluation"
    __table_args__ = (
        ForeignKeyConstraint(["model_id", "model_version"], ["model.model_id", "model.model_version"], name="fk_prediction_evaluation_model_version"),
        ForeignKeyConstraint(["market_identity_sha256"], ["market_definition.identity_sha256"], name="fk_prediction_evaluation_market_definition"),
        CheckConstraint("prediction_mode IN ('STRICT_PRE_MATCH', 'RETROSPECTIVE_RESEARCH')", name="ck_prediction_evaluation_mode"),
        CheckConstraint("evaluation_status IN ('passed', 'failed', 'insufficient_data')", name="ck_prediction_evaluation_status"),
        CheckConstraint("evaluation_period_start <= evaluation_period_end", name="ck_prediction_evaluation_period_order"),
        CheckConstraint("evaluation_sha256 ~ '^[0-9a-f]{64}$'", name="ck_prediction_evaluation_sha256"),
        CheckConstraint("jsonb_typeof(evaluation_data_reference) = 'object'", name="ck_prediction_evaluation_reference_object"),
        CheckConstraint("jsonb_typeof(metrics) = 'object'", name="ck_prediction_evaluation_metrics_object"),
        CheckConstraint("jsonb_typeof(baseline_metrics) = 'object'", name="ck_prediction_evaluation_baseline_object"),
        CheckConstraint("jsonb_typeof(comparison) = 'object'", name="ck_prediction_evaluation_comparison_object"),
        UniqueConstraint("evaluation_sha256", name="uq_prediction_evaluation_sha256"),
        Index("ix_prediction_evaluation_model_created_at", "model_id", "model_version", text("created_at DESC")),
        Index("ix_prediction_evaluation_market_period", "market_identity_sha256", "evaluation_period_start", "evaluation_period_end"),
    )

    evaluation_id: Mapped[UUID] = mapped_column(PostgreSQLUUID(as_uuid=True), primary_key=True)
    model_id: Mapped[UUID] = mapped_column(PostgreSQLUUID(as_uuid=True), nullable=False)
    model_version: Mapped[str] = mapped_column(Text, nullable=False)
    market_identity_sha256: Mapped[str] = mapped_column(CHAR(64), nullable=False)
    prediction_mode: Mapped[str] = mapped_column(Text, nullable=False)
    evaluation_period_start: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)
    evaluation_period_end: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)
    evaluation_sha256: Mapped[str] = mapped_column(CHAR(64), nullable=False)
    evaluation_data_reference: Mapped[dict[str, Any]] = mapped_column(JSONB, nullable=False)
    metrics: Mapped[dict[str, Any]] = mapped_column(JSONB, nullable=False)
    baseline_metrics: Mapped[dict[str, Any]] = mapped_column(JSONB, nullable=False)
    comparison: Mapped[dict[str, Any]] = mapped_column(JSONB, nullable=False)
    evaluation_status: Mapped[str] = mapped_column(Text, nullable=False)
    criteria_version: Mapped[str] = mapped_column(Text, nullable=False)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False, server_default=text("CURRENT_TIMESTAMP"))


class PredictionSettlement(Base):
    __tablename__ = "prediction_settlement"
    __table_args__ = (
        ForeignKeyConstraint(["supersedes_settlement_id", "prediction_id"], ["prediction_settlement.settlement_id", "prediction_settlement.prediction_id"], name="fk_settlement_supersedes_same_prediction"),
        UniqueConstraint("settlement_id", "prediction_id", name="uq_settlement_id_prediction"),
        UniqueConstraint("prediction_id", "settlement_revision", name="uq_settlement_prediction_revision"),
        ForeignKeyConstraint(["prediction_id"], ["prediction.prediction_id"], name="fk_settlement_prediction"),
        ForeignKeyConstraint(["result_observation_id"], ["result_observation.result_observation_id"], name="fk_settlement_result_observation"),
        CheckConstraint("settlement_status IN ('pending', 'provisional', 'final', 'corrected', 'void')", name="ck_prediction_settlement_status"),
        CheckConstraint("settlement_revision >= 1", name="ck_prediction_settlement_revision_positive"),
        CheckConstraint("settlement_result IS NULL OR jsonb_typeof(settlement_result) = 'object'", name="ck_prediction_settlement_result_object"),
        CheckConstraint("settlement_status NOT IN ('final', 'corrected') OR (result_observation_id IS NOT NULL AND settlement_result IS NOT NULL)", name="ck_prediction_final_settlement_has_evidence"),
        Index("ix_settlement_prediction_revision", "prediction_id", "settlement_revision"),
        Index("ix_settlement_status_settled_at", "settlement_status", "settled_at"),
    )

    settlement_id: Mapped[UUID] = mapped_column(PostgreSQLUUID(as_uuid=True), primary_key=True)
    prediction_id: Mapped[UUID] = mapped_column(PostgreSQLUUID(as_uuid=True), nullable=False)
    result_observation_id: Mapped[UUID | None] = mapped_column(PostgreSQLUUID(as_uuid=True))
    settlement_revision: Mapped[int] = mapped_column(nullable=False, server_default="1")
    settlement_status: Mapped[str] = mapped_column(Text, nullable=False)
    settlement_result: Mapped[dict[str, Any] | None] = mapped_column(JSONB)
    supersedes_settlement_id: Mapped[UUID | None] = mapped_column(PostgreSQLUUID(as_uuid=True))
    settled_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    reason: Mapped[str | None] = mapped_column(Text)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False, server_default=text("CURRENT_TIMESTAMP"))


class ModelPromotionDecision(Base):
    __tablename__ = "model_promotion_decision"
    __table_args__ = (
        ForeignKeyConstraint(["model_id", "model_version"], ["model.model_id", "model.model_version"], name="fk_promotion_model_version"),
        ForeignKeyConstraint(["evaluation_id", "model_id", "model_version"], ["model_evaluation.evaluation_id", "model_evaluation.model_id", "model_evaluation.model_version"], name="fk_promotion_evaluation_model_version"),
        ForeignKeyConstraint(["prediction_evaluation_id"], ["prediction_evaluation.evaluation_id"], name="fk_promotion_prediction_evaluation"),
        CheckConstraint("decision IN ('promoted', 'rejected', 'deferred')", name="ck_model_promotion_decision"),
        CheckConstraint("btrim(criteria_version) <> ''", name="ck_model_promotion_criteria_version_nonempty"),
        CheckConstraint("btrim(reason) <> ''", name="ck_model_promotion_reason_nonempty"),
        CheckConstraint("jsonb_typeof(evidence) = 'object'", name="ck_model_promotion_evidence_object"),
        Index("ix_model_promotion_model_decided_at", "model_id", text("decided_at DESC")),
    )

    decision_id: Mapped[UUID] = mapped_column(PostgreSQLUUID(as_uuid=True), primary_key=True)
    model_id: Mapped[UUID] = mapped_column(PostgreSQLUUID(as_uuid=True), nullable=False)
    model_version: Mapped[str] = mapped_column(Text, nullable=False)
    evaluation_id: Mapped[UUID] = mapped_column(PostgreSQLUUID(as_uuid=True), nullable=False)
    prediction_evaluation_id: Mapped[UUID | None] = mapped_column(PostgreSQLUUID(as_uuid=True))
    decision: Mapped[str] = mapped_column(Text, nullable=False)
    criteria_version: Mapped[str] = mapped_column(Text, nullable=False)
    decided_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)
    reason: Mapped[str] = mapped_column(Text, nullable=False)
    evidence: Mapped[dict[str, Any]] = mapped_column(JSONB, nullable=False)
