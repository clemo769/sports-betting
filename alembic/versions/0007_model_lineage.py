"""Add durable training runs, model evaluations, and active-model selection.

Revision ID: 0007_model_lineage
Revises: 0006_temporal_contract
Create Date: 2026-11-09
"""
from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa
from sqlalchemy.dialects import postgresql


revision: str = "0007_model_lineage"
down_revision: Union[str, Sequence[str], None] = "0006_temporal_contract"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


SHA256_PATTERN = "^[0-9a-f]{64}$"


def upgrade() -> None:
    op.create_table(
        "training_run",
        sa.Column("training_run_id", postgresql.UUID(as_uuid=True), primary_key=True),
        sa.Column("dataset_sha256", sa.CHAR(length=64), nullable=True),
        sa.Column("dataset_uri", sa.Text(), nullable=True),
        sa.Column("training_data_reference", postgresql.JSONB(astext_type=sa.Text()), nullable=False),
        sa.Column("configuration_reference", postgresql.JSONB(astext_type=sa.Text()), nullable=True),
        sa.Column("configuration_sha256", sa.CHAR(length=64), nullable=True),
        sa.Column("status", sa.Text(), nullable=False),
        sa.Column("started_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("finished_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False, server_default=sa.text("CURRENT_TIMESTAMP")),
        sa.CheckConstraint("dataset_sha256 IS NULL OR dataset_sha256 ~ '" + SHA256_PATTERN + "'", name="ck_training_run_dataset_sha256"),
        sa.CheckConstraint("configuration_sha256 IS NULL OR configuration_sha256 ~ '" + SHA256_PATTERN + "'", name="ck_training_run_configuration_sha256"),
        sa.CheckConstraint("jsonb_typeof(training_data_reference) = 'object'", name="ck_training_run_reference_object"),
        sa.CheckConstraint("configuration_reference IS NULL OR jsonb_typeof(configuration_reference) = 'object'", name="ck_training_run_configuration_object"),
        sa.CheckConstraint("status IN ('completed', 'legacy_unverified')", name="ck_training_run_status"),
        sa.CheckConstraint("finished_at IS NULL OR started_at IS NULL OR finished_at >= started_at", name="ck_training_run_finished_after_started"),
    )
    op.create_index("ix_training_run_dataset_sha256", "training_run", ["dataset_sha256"])
    op.execute(sa.text("""
        INSERT INTO training_run (training_run_id, training_data_reference, status, created_at)
        SELECT training_run_id,
               jsonb_build_object('lineage_status', 'legacy_unverified'),
               'legacy_unverified',
               min(created_at)
        FROM model
        GROUP BY training_run_id
        ON CONFLICT (training_run_id) DO NOTHING
    """))
    op.create_foreign_key(
        "fk_model_training_run_id_training_run",
        "model",
        "training_run",
        ["training_run_id"],
        ["training_run_id"],
    )

    op.create_table(
        "model_evaluation",
        sa.Column("evaluation_id", postgresql.UUID(as_uuid=True), primary_key=True),
        sa.Column("model_id", postgresql.UUID(as_uuid=True), nullable=False),
        sa.Column("model_version", sa.Text(), nullable=False),
        sa.Column("training_run_id", postgresql.UUID(as_uuid=True), nullable=False),
        sa.Column("artifact_content_hash", sa.CHAR(length=64), nullable=False),
        sa.Column("training_dataset_sha256", sa.CHAR(length=64), nullable=False),
        sa.Column("evaluation_dataset_sha256", sa.CHAR(length=64), nullable=False),
        sa.Column("evaluation_data_reference", postgresql.JSONB(astext_type=sa.Text()), nullable=False),
        sa.Column("evaluation_period_start", sa.DateTime(timezone=True), nullable=False),
        sa.Column("evaluation_period_end", sa.DateTime(timezone=True), nullable=False),
        sa.Column("split_policy", postgresql.JSONB(astext_type=sa.Text()), nullable=False),
        sa.Column("metrics", postgresql.JSONB(astext_type=sa.Text()), nullable=False),
        sa.Column("evaluation_configuration", postgresql.JSONB(astext_type=sa.Text()), nullable=False),
        sa.Column("feature_contracts", postgresql.JSONB(astext_type=sa.Text()), nullable=False),
        sa.Column("evaluation_status", sa.Text(), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False, server_default=sa.text("CURRENT_TIMESTAMP")),
        sa.ForeignKeyConstraint(
            ["model_id", "model_version"], ["model.model_id", "model.model_version"],
            name="fk_model_evaluation_model_version_model",
        ),
        sa.ForeignKeyConstraint(
            ["training_run_id"], ["training_run.training_run_id"],
            name="fk_model_evaluation_training_run_id_training_run",
        ),
        sa.UniqueConstraint("evaluation_id", "model_id", "model_version", name="uq_model_evaluation_id_model_version"),
        sa.CheckConstraint("artifact_content_hash ~ '" + SHA256_PATTERN + "'", name="ck_model_evaluation_artifact_sha256"),
        sa.CheckConstraint("training_dataset_sha256 ~ '" + SHA256_PATTERN + "'", name="ck_model_evaluation_training_dataset_sha256"),
        sa.CheckConstraint("evaluation_dataset_sha256 ~ '" + SHA256_PATTERN + "'", name="ck_model_evaluation_dataset_sha256"),
        sa.CheckConstraint("evaluation_period_start <= evaluation_period_end", name="ck_model_evaluation_period_order"),
        sa.CheckConstraint("evaluation_status IN ('passed', 'failed')", name="ck_model_evaluation_status"),
        sa.CheckConstraint("jsonb_typeof(evaluation_data_reference) = 'object'", name="ck_model_evaluation_data_reference_object"),
        sa.CheckConstraint("jsonb_typeof(split_policy) = 'object'", name="ck_model_evaluation_split_policy_object"),
        sa.CheckConstraint("jsonb_typeof(metrics) = 'object'", name="ck_model_evaluation_metrics_object"),
        sa.CheckConstraint("jsonb_typeof(evaluation_configuration) = 'object'", name="ck_model_evaluation_configuration_object"),
        sa.CheckConstraint("jsonb_typeof(feature_contracts) = 'object'", name="ck_model_evaluation_feature_contracts_object"),
    )
    op.create_index(
        "ix_model_evaluation_model_created_at",
        "model_evaluation",
        ["model_id", "model_version", "created_at"],
    )
    op.create_index("ix_model_evaluation_dataset_sha256", "model_evaluation", ["evaluation_dataset_sha256"])

    op.create_table(
        "active_model",
        sa.Column("model_id", postgresql.UUID(as_uuid=True), primary_key=True),
        sa.Column("model_version", sa.Text(), nullable=False),
        sa.Column("evaluation_id", postgresql.UUID(as_uuid=True), nullable=False),
        sa.Column("activated_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("activated_by", sa.Text(), nullable=True),
        sa.Column("activation_reason", sa.Text(), nullable=False),
        sa.ForeignKeyConstraint(
            ["model_id", "model_version"], ["model.model_id", "model.model_version"],
            name="fk_active_model_model_version_model",
        ),
        sa.ForeignKeyConstraint(
            ["evaluation_id", "model_id", "model_version"],
            ["model_evaluation.evaluation_id", "model_evaluation.model_id", "model_evaluation.model_version"],
            name="fk_active_model_evaluation_model_version",
        ),
        sa.CheckConstraint("btrim(activation_reason) <> ''", name="ck_active_model_reason_nonempty"),
        sa.CheckConstraint("activated_by IS NULL OR btrim(activated_by) <> ''", name="ck_active_model_actor_nonempty"),
    )


def downgrade() -> None:
    op.drop_table("active_model")
    op.drop_index("ix_model_evaluation_dataset_sha256", table_name="model_evaluation")
    op.drop_index("ix_model_evaluation_model_created_at", table_name="model_evaluation")
    op.drop_table("model_evaluation")
    op.drop_constraint("fk_model_training_run_id_training_run", "model", type_="foreignkey")
    op.drop_index("ix_training_run_dataset_sha256", table_name="training_run")
    op.drop_table("training_run")
