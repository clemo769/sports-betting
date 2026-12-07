"""Add source registry and immutable capture run records.

Revision ID: 0009_source_registry_capture
Revises: 0008_sport_market_identity
Create Date: 2026-12-07
"""
from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa
from sqlalchemy.dialects import postgresql


revision: str = "0009_source_registry_capture"
down_revision: Union[str, Sequence[str], None] = "0008_sport_market_identity"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    op.create_table(
        "source_registry_entry",
        sa.Column("source_key", sa.Text(), primary_key=True),
        sa.Column("provider", sa.Text(), nullable=False),
        sa.Column("coverage", postgresql.JSONB(astext_type=sa.Text()), nullable=False),
        sa.Column("data_types", postgresql.JSONB(astext_type=sa.Text()), nullable=False),
        sa.Column("adapter_entrypoint", sa.Text(), nullable=False),
        sa.Column("reliability_class", sa.Text(), nullable=False),
        sa.Column("provenance_class", sa.Text(), nullable=False),
        sa.Column("availability_capabilities", postgresql.JSONB(astext_type=sa.Text()), nullable=False),
        sa.Column("capture_interval_seconds", sa.Integer(), nullable=True),
        sa.Column("enabled", sa.Boolean(), nullable=False, server_default=sa.text("true")),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False, server_default=sa.text("CURRENT_TIMESTAMP")),
        sa.Column("updated_at", sa.DateTime(timezone=True), nullable=False, server_default=sa.text("CURRENT_TIMESTAMP")),
        sa.CheckConstraint("btrim(source_key) <> ''", name="ck_source_registry_source_key_nonempty"),
        sa.CheckConstraint("btrim(provider) <> ''", name="ck_source_registry_provider_nonempty"),
        sa.CheckConstraint("btrim(adapter_entrypoint) <> ''", name="ck_source_registry_adapter_nonempty"),
        sa.CheckConstraint("capture_interval_seconds IS NULL OR capture_interval_seconds > 0", name="ck_source_registry_capture_interval_positive"),
        sa.CheckConstraint("jsonb_typeof(coverage) = 'object'", name="ck_source_registry_coverage_object"),
        sa.CheckConstraint("jsonb_typeof(data_types) = 'array'", name="ck_source_registry_data_types_array"),
        sa.CheckConstraint("jsonb_typeof(availability_capabilities) = 'array'", name="ck_source_registry_availability_array"),
    )
    op.create_index("ix_source_registry_enabled", "source_registry_entry", ["enabled"])

    op.create_table(
        "capture_run",
        sa.Column("capture_id", postgresql.UUID(as_uuid=True), primary_key=True),
        sa.Column("source_key", sa.Text(), nullable=False),
        sa.Column("status", sa.Text(), nullable=False),
        sa.Column("capture_observed_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("snapshot_sha256", sa.CHAR(length=64), nullable=True),
        sa.Column("snapshot_path", sa.Text(), nullable=True),
        sa.Column("manifest_path", sa.Text(), nullable=True),
        sa.Column("manifest_sha256", sa.CHAR(length=64), nullable=True),
        sa.Column("record_count", sa.Integer(), nullable=False),
        sa.Column("source_record_ids", postgresql.JSONB(astext_type=sa.Text()), nullable=False, server_default=sa.text("'[]'::jsonb")),
        sa.Column("metadata_json", postgresql.JSONB(astext_type=sa.Text()), nullable=False, server_default=sa.text("'{}'::jsonb")),
        sa.Column("previous_capture_id", postgresql.UUID(as_uuid=True), nullable=True),
        sa.Column("duplicate_of_capture_id", postgresql.UUID(as_uuid=True), nullable=True),
        sa.Column("error", sa.Text(), nullable=True),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False, server_default=sa.text("CURRENT_TIMESTAMP")),
        sa.ForeignKeyConstraint(["source_key"], ["source_registry_entry.source_key"], name="fk_capture_run_source_registry"),
        sa.ForeignKeyConstraint(["previous_capture_id"], ["capture_run.capture_id"], name="fk_capture_run_previous_capture"),
        sa.ForeignKeyConstraint(["duplicate_of_capture_id"], ["capture_run.capture_id"], name="fk_capture_run_duplicate_of"),
        sa.CheckConstraint("status IN ('succeeded', 'duplicate', 'failed')", name="ck_capture_run_status"),
        sa.CheckConstraint("record_count >= 0", name="ck_capture_run_record_count_nonnegative"),
        sa.CheckConstraint("snapshot_sha256 IS NULL OR (char_length(snapshot_sha256) = 64 AND snapshot_sha256 ~ '^[0-9a-f]{64}$')", name="ck_capture_run_snapshot_sha256"),
        sa.CheckConstraint("manifest_sha256 IS NULL OR (char_length(manifest_sha256) = 64 AND manifest_sha256 ~ '^[0-9a-f]{64}$')", name="ck_capture_run_manifest_sha256"),
        sa.CheckConstraint("(status = 'failed' AND error IS NOT NULL) OR status <> 'failed'", name="ck_capture_run_failure_has_error"),
    )
    op.create_index("ix_capture_run_source_captured_at", "capture_run", ["source_key", sa.text("capture_observed_at DESC")])
    op.create_index("ix_capture_run_status_captured_at", "capture_run", ["status", sa.text("capture_observed_at DESC")])
    op.create_index("ix_capture_run_snapshot_sha256", "capture_run", ["snapshot_sha256"])


def downgrade() -> None:
    op.drop_index("ix_capture_run_snapshot_sha256", table_name="capture_run")
    op.drop_index("ix_capture_run_status_captured_at", table_name="capture_run")
    op.drop_index("ix_capture_run_source_captured_at", table_name="capture_run")
    op.drop_table("capture_run")
    op.drop_index("ix_source_registry_enabled", table_name="source_registry_entry")
    op.drop_table("source_registry_entry")
