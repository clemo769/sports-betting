"""Enforce immutable strict pre-match snapshot content identity.

Revision ID: 0012_feature_set_identity
Revises: 0011_prediction_evaluation
Create Date: 2026-12-11
"""
from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa


revision: str = "0012_feature_set_identity"
down_revision: Union[str, Sequence[str], None] = "0011_prediction_evaluation"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    op.create_index(
        "uq_feature_set_strict_content_identity",
        "feature_set",
        ["match_id", "prediction_cutoff", "artifact_content_hash"],
        unique=True,
        postgresql_where=sa.text(
            "prediction_mode = 'STRICT_PRE_MATCH' "
            "AND artifact_content_hash IS NOT NULL"
        ),
    )
    op.create_index(
        "ix_feature_set_strict_match_cutoff",
        "feature_set",
        ["match_id", sa.text("prediction_cutoff DESC"), sa.text("created_at DESC")],
        postgresql_where=sa.text("prediction_mode = 'STRICT_PRE_MATCH'"),
    )


def downgrade() -> None:
    op.drop_index("ix_feature_set_strict_match_cutoff", table_name="feature_set")
    op.drop_index("uq_feature_set_strict_content_identity", table_name="feature_set")
