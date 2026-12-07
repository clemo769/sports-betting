"""Persist prediction evaluations and complete attempt/promotion lineage.

Revision ID: 0011_prediction_evaluation
Revises: 0010_prediction_lifecycle
Create Date: 2026-12-07
"""
from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa
from sqlalchemy.dialects import postgresql


revision: str = "0011_prediction_evaluation"
down_revision: Union[str, Sequence[str], None] = "0010_prediction_lifecycle"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    op.add_column("prediction_attempt", sa.Column("model_id", postgresql.UUID(as_uuid=True), nullable=True))
    op.add_column("prediction_attempt", sa.Column("model_version", sa.Text(), nullable=True))
    op.add_column("prediction_attempt", sa.Column("ranking_score", sa.Numeric(), nullable=True))
    op.create_foreign_key(
        "fk_prediction_attempt_model_version",
        "prediction_attempt",
        "model",
        ["model_id", "model_version"],
        ["model_id", "model_version"],
    )
    op.create_check_constraint(
        "ck_prediction_attempt_model_version_pair",
        "prediction_attempt",
        "(model_id IS NULL AND model_version IS NULL) OR "
        "(model_id IS NOT NULL AND model_version IS NOT NULL)",
    )

    op.create_table(
        "prediction_evaluation",
        sa.Column("evaluation_id", postgresql.UUID(as_uuid=True), primary_key=True),
        sa.Column("model_id", postgresql.UUID(as_uuid=True), nullable=False),
        sa.Column("model_version", sa.Text(), nullable=False),
        sa.Column("market_identity_sha256", sa.CHAR(length=64), nullable=False),
        sa.Column("prediction_mode", sa.Text(), nullable=False),
        sa.Column("evaluation_period_start", sa.DateTime(timezone=True), nullable=False),
        sa.Column("evaluation_period_end", sa.DateTime(timezone=True), nullable=False),
        sa.Column("evaluation_sha256", sa.CHAR(length=64), nullable=False),
        sa.Column("evaluation_data_reference", postgresql.JSONB(astext_type=sa.Text()), nullable=False),
        sa.Column("metrics", postgresql.JSONB(astext_type=sa.Text()), nullable=False),
        sa.Column("baseline_metrics", postgresql.JSONB(astext_type=sa.Text()), nullable=False),
        sa.Column("comparison", postgresql.JSONB(astext_type=sa.Text()), nullable=False),
        sa.Column("evaluation_status", sa.Text(), nullable=False),
        sa.Column("criteria_version", sa.Text(), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False, server_default=sa.text("CURRENT_TIMESTAMP")),
        sa.ForeignKeyConstraint(
            ["model_id", "model_version"],
            ["model.model_id", "model.model_version"],
            name="fk_prediction_evaluation_model_version",
        ),
        sa.ForeignKeyConstraint(
            ["market_identity_sha256"],
            ["market_definition.identity_sha256"],
            name="fk_prediction_evaluation_market_definition",
        ),
        sa.CheckConstraint(
            "prediction_mode IN ('STRICT_PRE_MATCH', 'RETROSPECTIVE_RESEARCH')",
            name="ck_prediction_evaluation_mode",
        ),
        sa.CheckConstraint(
            "evaluation_status IN ('passed', 'failed', 'insufficient_data')",
            name="ck_prediction_evaluation_status",
        ),
        sa.CheckConstraint(
            "evaluation_period_start <= evaluation_period_end",
            name="ck_prediction_evaluation_period_order",
        ),
        sa.CheckConstraint(
            "evaluation_sha256 ~ '^[0-9a-f]{64}$'",
            name="ck_prediction_evaluation_sha256",
        ),
        sa.CheckConstraint(
            "jsonb_typeof(evaluation_data_reference) = 'object'",
            name="ck_prediction_evaluation_reference_object",
        ),
        sa.CheckConstraint("jsonb_typeof(metrics) = 'object'", name="ck_prediction_evaluation_metrics_object"),
        sa.CheckConstraint(
            "jsonb_typeof(baseline_metrics) = 'object'",
            name="ck_prediction_evaluation_baseline_object",
        ),
        sa.CheckConstraint("jsonb_typeof(comparison) = 'object'", name="ck_prediction_evaluation_comparison_object"),
        sa.UniqueConstraint("evaluation_sha256", name="uq_prediction_evaluation_sha256"),
    )
    op.create_index(
        "ix_prediction_evaluation_model_created_at",
        "prediction_evaluation",
        ["model_id", "model_version", sa.text("created_at DESC")],
    )
    op.create_index(
        "ix_prediction_evaluation_market_period",
        "prediction_evaluation",
        ["market_identity_sha256", "evaluation_period_start", "evaluation_period_end"],
    )

    op.add_column(
        "model_promotion_decision",
        sa.Column("prediction_evaluation_id", postgresql.UUID(as_uuid=True), nullable=True),
    )
    op.create_foreign_key(
        "fk_promotion_prediction_evaluation",
        "model_promotion_decision",
        "prediction_evaluation",
        ["prediction_evaluation_id"],
        ["evaluation_id"],
    )


def downgrade() -> None:
    op.drop_constraint("fk_promotion_prediction_evaluation", "model_promotion_decision", type_="foreignkey")
    op.drop_column("model_promotion_decision", "prediction_evaluation_id")
    op.drop_index("ix_prediction_evaluation_market_period", table_name="prediction_evaluation")
    op.drop_index("ix_prediction_evaluation_model_created_at", table_name="prediction_evaluation")
    op.drop_table("prediction_evaluation")
    op.drop_constraint("ck_prediction_attempt_model_version_pair", "prediction_attempt", type_="check")
    op.drop_constraint("fk_prediction_attempt_model_version", "prediction_attempt", type_="foreignkey")
    op.drop_column("prediction_attempt", "ranking_score")
    op.drop_column("prediction_attempt", "model_version")
    op.drop_column("prediction_attempt", "model_id")
