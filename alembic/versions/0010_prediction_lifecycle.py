"""Add qualification attempts, settlements, and promotion decisions.

Revision ID: 0010_prediction_lifecycle
Revises: 0009_source_registry_capture
Create Date: 2026-12-07
"""
from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa
from sqlalchemy.dialects import postgresql

revision: str = "0010_prediction_lifecycle"
down_revision: Union[str, Sequence[str], None] = "0009_source_registry_capture"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    op.create_table(
        "prediction_attempt",
        sa.Column("attempt_id", postgresql.UUID(as_uuid=True), primary_key=True),
        sa.Column("match_id", postgresql.UUID(as_uuid=True), nullable=False),
        sa.Column("sport_code", sa.Text(), nullable=False),
        sa.Column("market_identity_sha256", sa.CHAR(length=64), nullable=False),
        sa.Column("prediction_mode", sa.Text(), nullable=False),
        sa.Column("prediction_cutoff", sa.DateTime(timezone=True), nullable=False),
        sa.Column("attempt_revision", sa.Integer(), nullable=False, server_default="1"),
        sa.Column("status", sa.Text(), nullable=False),
        sa.Column("prediction_id", postgresql.UUID(as_uuid=True), nullable=True),
        sa.Column("criteria_version", sa.Text(), nullable=True),
        sa.Column("criteria", postgresql.JSONB(astext_type=sa.Text()), nullable=False),
        sa.Column("reasons", postgresql.JSONB(astext_type=sa.Text()), nullable=False),
        sa.Column("uncertainty", postgresql.JSONB(astext_type=sa.Text()), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False, server_default=sa.text("CURRENT_TIMESTAMP")),
        sa.ForeignKeyConstraint(["match_id", "sport_code"], ["match.match_id", "match.sport"], name="fk_prediction_attempt_match_sport"),
        sa.ForeignKeyConstraint(["market_identity_sha256", "sport_code"], ["market_definition.identity_sha256", "market_definition.sport_code"], name="fk_prediction_attempt_market_sport"),
        sa.ForeignKeyConstraint(["prediction_id"], ["prediction.prediction_id"], name="fk_prediction_attempt_prediction"),
        sa.CheckConstraint("prediction_mode IN ('STRICT_PRE_MATCH', 'RETROSPECTIVE_RESEARCH')", name="ck_prediction_attempt_mode"),
        sa.CheckConstraint("status IN ('qualified', 'unqualified', 'abstained', 'unavailable')", name="ck_prediction_attempt_status"),
        sa.CheckConstraint("attempt_revision >= 1", name="ck_prediction_attempt_revision_positive"),
        sa.CheckConstraint("jsonb_typeof(reasons) = 'array'", name="ck_prediction_attempt_reasons_array"),
        sa.CheckConstraint("jsonb_typeof(uncertainty) = 'object'", name="ck_prediction_attempt_uncertainty_object"),
        sa.CheckConstraint("jsonb_typeof(criteria) = 'object'", name="ck_prediction_attempt_criteria_object"),
        sa.CheckConstraint("status NOT IN ('qualified', 'unqualified') OR prediction_id IS NOT NULL", name="ck_prediction_attempt_valid_decision_has_prediction"),
        sa.CheckConstraint("status NOT IN ('abstained', 'unavailable') OR prediction_id IS NULL", name="ck_prediction_attempt_no_prediction_for_abstention"),
        sa.UniqueConstraint("match_id", "market_identity_sha256", "prediction_mode", "prediction_cutoff", "attempt_revision", name="uq_prediction_attempt_context_revision"),
    )
    op.create_index("ix_prediction_attempt_match_cutoff", "prediction_attempt", ["match_id", sa.text("prediction_cutoff DESC")])
    op.create_index("ix_prediction_attempt_market_status", "prediction_attempt", ["market_identity_sha256", "status"])

    op.create_table(
        "prediction_settlement",
        sa.Column("settlement_id", postgresql.UUID(as_uuid=True), primary_key=True),
        sa.Column("prediction_id", postgresql.UUID(as_uuid=True), nullable=False),
        sa.Column("result_observation_id", postgresql.UUID(as_uuid=True), nullable=True),
        sa.Column("settlement_revision", sa.Integer(), nullable=False, server_default="1"),
        sa.Column("settlement_status", sa.Text(), nullable=False),
        sa.Column("settlement_result", postgresql.JSONB(astext_type=sa.Text()), nullable=True),
        sa.Column("supersedes_settlement_id", postgresql.UUID(as_uuid=True), nullable=True),
        sa.Column("settled_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("reason", sa.Text(), nullable=True),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False, server_default=sa.text("CURRENT_TIMESTAMP")),
        sa.ForeignKeyConstraint(["prediction_id"], ["prediction.prediction_id"], name="fk_settlement_prediction"),
        sa.ForeignKeyConstraint(["result_observation_id"], ["result_observation.result_observation_id"], name="fk_settlement_result_observation"),
        sa.ForeignKeyConstraint(["supersedes_settlement_id", "prediction_id"], ["prediction_settlement.settlement_id", "prediction_settlement.prediction_id"], name="fk_settlement_supersedes_same_prediction"),
        sa.UniqueConstraint("settlement_id", "prediction_id", name="uq_settlement_id_prediction"),
        sa.UniqueConstraint("prediction_id", "settlement_revision", name="uq_settlement_prediction_revision"),
        sa.CheckConstraint("settlement_status IN ('pending', 'provisional', 'final', 'corrected', 'void')", name="ck_prediction_settlement_status"),
        sa.CheckConstraint("settlement_revision >= 1", name="ck_prediction_settlement_revision_positive"),
        sa.CheckConstraint("settlement_result IS NULL OR jsonb_typeof(settlement_result) = 'object'", name="ck_prediction_settlement_result_object"),
        sa.CheckConstraint("settlement_status NOT IN ('final', 'corrected') OR (result_observation_id IS NOT NULL AND settlement_result IS NOT NULL)", name="ck_prediction_final_settlement_has_evidence"),
    )
    op.create_index("ix_settlement_prediction_revision", "prediction_settlement", ["prediction_id", "settlement_revision"])
    op.create_index("ix_settlement_status_settled_at", "prediction_settlement", ["settlement_status", "settled_at"])

    op.create_table(
        "model_promotion_decision",
        sa.Column("decision_id", postgresql.UUID(as_uuid=True), primary_key=True),
        sa.Column("model_id", postgresql.UUID(as_uuid=True), nullable=False),
        sa.Column("model_version", sa.Text(), nullable=False),
        sa.Column("evaluation_id", postgresql.UUID(as_uuid=True), nullable=False),
        sa.Column("decision", sa.Text(), nullable=False),
        sa.Column("criteria_version", sa.Text(), nullable=False),
        sa.Column("decided_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("reason", sa.Text(), nullable=False),
        sa.Column("evidence", postgresql.JSONB(astext_type=sa.Text()), nullable=False),
        sa.ForeignKeyConstraint(["model_id", "model_version"], ["model.model_id", "model.model_version"], name="fk_promotion_model_version"),
        sa.ForeignKeyConstraint(["evaluation_id", "model_id", "model_version"], ["model_evaluation.evaluation_id", "model_evaluation.model_id", "model_evaluation.model_version"], name="fk_promotion_evaluation_model_version"),
        sa.CheckConstraint("decision IN ('promoted', 'rejected', 'deferred')", name="ck_model_promotion_decision"),
        sa.CheckConstraint("btrim(criteria_version) <> ''", name="ck_model_promotion_criteria_version_nonempty"),
        sa.CheckConstraint("btrim(reason) <> ''", name="ck_model_promotion_reason_nonempty"),
        sa.CheckConstraint("jsonb_typeof(evidence) = 'object'", name="ck_model_promotion_evidence_object"),
    )
    op.create_index("ix_model_promotion_model_decided_at", "model_promotion_decision", ["model_id", sa.text("decided_at DESC")])


def downgrade() -> None:
    op.drop_index("ix_model_promotion_model_decided_at", table_name="model_promotion_decision")
    op.drop_table("model_promotion_decision")
    op.drop_index("ix_settlement_status_settled_at", table_name="prediction_settlement")
    op.drop_index("ix_settlement_prediction_revision", table_name="prediction_settlement")
    op.drop_table("prediction_settlement")
    op.drop_index("ix_prediction_attempt_market_status", table_name="prediction_attempt")
    op.drop_index("ix_prediction_attempt_match_cutoff", table_name="prediction_attempt")
    op.drop_table("prediction_attempt")
