"""Add canonical sport and market identity to model lineage.

Revision ID: 0008_sport_market_identity
Revises: 0007_model_lineage
Create Date: 2026-11-16
"""
from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa
from sqlalchemy.dialects import postgresql


revision: str = "0008_sport_market_identity"
down_revision: Union[str, Sequence[str], None] = "0007_model_lineage"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


IDENTITY_HASH = "^[0-9a-f]{64}$"


def upgrade() -> None:
    op.create_table(
        "market_definition",
        sa.Column("identity_sha256", sa.CHAR(length=64), primary_key=True),
        sa.Column("sport_code", sa.Text(), nullable=False),
        sa.Column("market_code", sa.Text(), nullable=False),
        sa.Column("identity_spec_version", sa.Text(), nullable=False),
        sa.Column("canonical_variant", postgresql.JSONB(astext_type=sa.Text()), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False, server_default=sa.text("CURRENT_TIMESTAMP")),
        sa.CheckConstraint("identity_sha256 ~ '" + IDENTITY_HASH + "'", name="ck_market_definition_identity_sha256"),
        sa.CheckConstraint("btrim(sport_code) <> ''", name="ck_market_definition_sport_nonempty"),
        sa.CheckConstraint("btrim(market_code) <> ''", name="ck_market_definition_code_nonempty"),
        sa.CheckConstraint("btrim(identity_spec_version) <> ''", name="ck_market_definition_spec_version_nonempty"),
        sa.CheckConstraint("jsonb_typeof(canonical_variant) IN ('array', 'object')", name="ck_market_definition_variant_json"),
        sa.UniqueConstraint(
            "sport_code", "market_code", "identity_spec_version", "canonical_variant",
            name="uq_market_definition_canonical_identity",
        ),
        sa.UniqueConstraint("identity_sha256", "sport_code", name="uq_market_definition_identity_sport"),
    )
    op.create_index("ix_market_definition_sport_code", "market_definition", ["sport_code"])
    op.create_index("ix_market_definition_market_code", "market_definition", ["market_code"])

    op.create_table(
        "model_family",
        sa.Column("model_id", postgresql.UUID(as_uuid=True), primary_key=True),
        sa.Column("market_identity_sha256", sa.CHAR(length=64), nullable=True),
        sa.Column("identity_status", sa.Text(), nullable=False, server_default="unknown"),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False, server_default=sa.text("CURRENT_TIMESTAMP")),
        sa.ForeignKeyConstraint(
            ["market_identity_sha256"], ["market_definition.identity_sha256"],
            name="fk_model_family_market_identity_market_definition",
        ),
        sa.UniqueConstraint("model_id", "market_identity_sha256", name="uq_model_family_id_market"),
        sa.CheckConstraint("identity_status IN ('verified', 'unknown')", name="ck_model_family_identity_status"),
        sa.CheckConstraint(
            "(identity_status = 'verified' AND market_identity_sha256 IS NOT NULL) OR "
            "(identity_status = 'unknown' AND market_identity_sha256 IS NULL)",
            name="ck_model_family_identity_status_consistent",
        ),
    )
    op.create_index("ix_model_family_market_identity", "model_family", ["market_identity_sha256"])
    op.execute(sa.text("""
        INSERT INTO model_family (model_id, market_identity_sha256, identity_status)
        SELECT model_id, NULL, 'unknown'
        FROM model
        GROUP BY model_id
        ON CONFLICT (model_id) DO NOTHING
    """))

    op.create_unique_constraint("uq_match_id_sport", "match", ["match_id", "sport"])

    op.add_column("training_run", sa.Column("market_identity_sha256", sa.CHAR(length=64), nullable=True))
    op.add_column(
        "training_run",
        sa.Column("identity_status", sa.Text(), nullable=False, server_default="unknown"),
    )
    op.create_foreign_key(
        "fk_training_run_market_identity_market_definition",
        "training_run", "market_definition", ["market_identity_sha256"], ["identity_sha256"],
    )
    op.create_unique_constraint(
        "uq_training_run_id_market_identity", "training_run",
        ["training_run_id", "market_identity_sha256"],
    )
    op.create_check_constraint(
        "ck_training_run_identity_status", "training_run",
        "identity_status IN ('verified', 'unknown')",
    )
    op.create_check_constraint(
        "ck_training_run_identity_status_consistent", "training_run",
        "(identity_status = 'verified' AND market_identity_sha256 IS NOT NULL) OR "
        "(identity_status = 'unknown' AND market_identity_sha256 IS NULL)",
    )
    op.create_index("ix_training_run_market_identity", "training_run", ["market_identity_sha256"])

    op.add_column("model", sa.Column("market_identity_sha256", sa.CHAR(length=64), nullable=True))
    op.add_column(
        "model",
        sa.Column("market_identity_status", sa.Text(), nullable=False, server_default="unknown"),
    )
    op.create_foreign_key(
        "fk_model_family_id_model_family", "model", "model_family", ["model_id"], ["model_id"]
    )
    op.create_foreign_key(
        "fk_model_version_family_market_identity", "model", "model_family",
        ["model_id", "market_identity_sha256"], ["model_id", "market_identity_sha256"],
    )
    op.create_foreign_key(
        "fk_model_version_training_run_market_identity", "model", "training_run",
        ["training_run_id", "market_identity_sha256"],
        ["training_run_id", "market_identity_sha256"],
    )
    op.create_unique_constraint(
        "uq_model_version_identity_market", "model",
        ["model_id", "model_version", "market_identity_sha256"],
    )
    op.create_check_constraint(
        "ck_model_market_identity_status", "model",
        "market_identity_status IN ('verified', 'unknown')",
    )
    op.create_check_constraint(
        "ck_model_market_identity_status_consistent", "model",
        "(market_identity_status = 'verified' AND market_identity_sha256 IS NOT NULL) OR "
        "(market_identity_status = 'unknown' AND market_identity_sha256 IS NULL)",
    )
    op.create_index("ix_model_market_identity", "model", ["market_identity_sha256"])

    op.add_column("model_evaluation", sa.Column("market_identity_sha256", sa.CHAR(length=64), nullable=True))
    op.add_column(
        "model_evaluation",
        sa.Column("identity_status", sa.Text(), nullable=False, server_default="unknown"),
    )
    op.create_foreign_key(
        "fk_model_evaluation_market_definition", "model_evaluation", "market_definition",
        ["market_identity_sha256"], ["identity_sha256"],
    )
    op.create_foreign_key(
        "fk_model_evaluation_family_market_identity", "model_evaluation", "model_family",
        ["model_id", "market_identity_sha256"], ["model_id", "market_identity_sha256"],
    )
    op.create_foreign_key(
        "fk_model_evaluation_run_market_identity", "model_evaluation", "training_run",
        ["training_run_id", "market_identity_sha256"],
        ["training_run_id", "market_identity_sha256"],
    )
    op.create_unique_constraint(
        "uq_model_evaluation_id_version_market", "model_evaluation",
        ["evaluation_id", "model_id", "model_version", "market_identity_sha256"],
    )
    op.create_check_constraint(
        "ck_model_evaluation_identity_status", "model_evaluation",
        "identity_status IN ('verified', 'unknown')",
    )
    op.create_check_constraint(
        "ck_model_evaluation_identity_status_consistent", "model_evaluation",
        "(identity_status = 'verified' AND market_identity_sha256 IS NOT NULL) OR "
        "(identity_status = 'unknown' AND market_identity_sha256 IS NULL)",
    )
    op.create_index("ix_model_evaluation_market_identity", "model_evaluation", ["market_identity_sha256"])

    op.add_column("active_model", sa.Column("market_identity_sha256", sa.CHAR(length=64), nullable=True))
    op.add_column(
        "active_model",
        sa.Column("identity_status", sa.Text(), nullable=False, server_default="unknown"),
    )
    op.create_foreign_key(
        "fk_active_model_family_market_identity", "active_model", "model_family",
        ["model_id", "market_identity_sha256"], ["model_id", "market_identity_sha256"],
    )
    op.create_foreign_key(
        "fk_active_model_evaluation_market_identity", "active_model", "model_evaluation",
        ["evaluation_id", "model_id", "model_version", "market_identity_sha256"],
        ["evaluation_id", "model_id", "model_version", "market_identity_sha256"],
    )
    op.create_check_constraint(
        "ck_active_model_identity_status", "active_model",
        "identity_status IN ('verified', 'unknown')",
    )
    op.create_check_constraint(
        "ck_active_model_identity_status_consistent", "active_model",
        "(identity_status = 'verified' AND market_identity_sha256 IS NOT NULL) OR "
        "(identity_status = 'unknown' AND market_identity_sha256 IS NULL)",
    )
    op.create_index(
        "uq_active_model_market_identity", "active_model", ["market_identity_sha256"],
        unique=True,
        postgresql_where=sa.text(
            "market_identity_sha256 IS NOT NULL AND identity_status = 'verified'"
        ),
    )

    op.add_column("prediction", sa.Column("sport_code", sa.Text(), nullable=True))
    op.add_column("prediction", sa.Column("market_identity_sha256", sa.CHAR(length=64), nullable=True))
    op.add_column(
        "prediction",
        sa.Column("market_identity_status", sa.Text(), nullable=False, server_default="unknown"),
    )
    op.create_foreign_key(
        "fk_prediction_match_sport", "prediction", "match",
        ["match_id", "sport_code"], ["match_id", "sport"],
    )
    op.create_foreign_key(
        "fk_prediction_market_sport", "prediction", "market_definition",
        ["market_identity_sha256", "sport_code"], ["identity_sha256", "sport_code"],
    )
    op.create_foreign_key(
        "fk_prediction_model_market_identity", "prediction", "model_family",
        ["model_id", "market_identity_sha256"], ["model_id", "market_identity_sha256"],
    )
    op.create_check_constraint(
        "ck_prediction_market_identity_status", "prediction",
        "market_identity_status IN ('verified', 'unknown')",
    )
    op.create_check_constraint(
        "ck_prediction_market_identity_status_consistent", "prediction",
        "(market_identity_status = 'verified' AND market_identity_sha256 IS NOT NULL AND sport_code IS NOT NULL) OR "
        "(market_identity_status = 'unknown' AND market_identity_sha256 IS NULL AND sport_code IS NULL)",
    )
    op.create_index(
        "ix_prediction_sport_market_predicted_at", "prediction",
        ["sport_code", "market_identity_sha256", sa.text("predicted_at DESC")],
    )


def downgrade() -> None:
    connection = op.get_bind()
    has_identity_data = connection.execute(sa.text("""
        SELECT
            EXISTS (SELECT 1 FROM market_definition) OR
            EXISTS (SELECT 1 FROM model_family WHERE identity_status = 'verified') OR
            EXISTS (SELECT 1 FROM training_run WHERE identity_status = 'verified') OR
            EXISTS (SELECT 1 FROM model WHERE market_identity_status = 'verified') OR
            EXISTS (SELECT 1 FROM model_evaluation WHERE identity_status = 'verified') OR
            EXISTS (SELECT 1 FROM active_model WHERE identity_status = 'verified') OR
            EXISTS (SELECT 1 FROM prediction WHERE market_identity_status = 'verified')
    """)).scalar_one()
    if has_identity_data:
        raise RuntimeError(
            "refusing to downgrade populated sport/market identity data; export or explicitly archive it first"
        )

    op.drop_index("ix_prediction_sport_market_predicted_at", table_name="prediction")
    op.drop_constraint("ck_prediction_market_identity_status_consistent", "prediction", type_="check")
    op.drop_constraint("ck_prediction_market_identity_status", "prediction", type_="check")
    op.drop_constraint("fk_prediction_model_market_identity", "prediction", type_="foreignkey")
    op.drop_constraint("fk_prediction_market_sport", "prediction", type_="foreignkey")
    op.drop_constraint("fk_prediction_match_sport", "prediction", type_="foreignkey")
    op.drop_column("prediction", "market_identity_status")
    op.drop_column("prediction", "market_identity_sha256")
    op.drop_column("prediction", "sport_code")

    op.drop_index("uq_active_model_market_identity", table_name="active_model")
    op.drop_constraint("ck_active_model_identity_status_consistent", "active_model", type_="check")
    op.drop_constraint("ck_active_model_identity_status", "active_model", type_="check")
    op.drop_constraint("fk_active_model_evaluation_market_identity", "active_model", type_="foreignkey")
    op.drop_constraint("fk_active_model_family_market_identity", "active_model", type_="foreignkey")
    op.drop_column("active_model", "identity_status")
    op.drop_column("active_model", "market_identity_sha256")

    op.drop_index("ix_model_evaluation_market_identity", table_name="model_evaluation")
    op.drop_constraint("ck_model_evaluation_identity_status_consistent", "model_evaluation", type_="check")
    op.drop_constraint("ck_model_evaluation_identity_status", "model_evaluation", type_="check")
    op.drop_constraint("uq_model_evaluation_id_version_market", "model_evaluation", type_="unique")
    op.drop_constraint("fk_model_evaluation_run_market_identity", "model_evaluation", type_="foreignkey")
    op.drop_constraint("fk_model_evaluation_family_market_identity", "model_evaluation", type_="foreignkey")
    op.drop_constraint("fk_model_evaluation_market_definition", "model_evaluation", type_="foreignkey")
    op.drop_column("model_evaluation", "identity_status")
    op.drop_column("model_evaluation", "market_identity_sha256")

    op.drop_index("ix_model_market_identity", table_name="model")
    op.drop_constraint("ck_model_market_identity_status_consistent", "model", type_="check")
    op.drop_constraint("ck_model_market_identity_status", "model", type_="check")
    op.drop_constraint("uq_model_version_identity_market", "model", type_="unique")
    op.drop_constraint("fk_model_version_training_run_market_identity", "model", type_="foreignkey")
    op.drop_constraint("fk_model_version_family_market_identity", "model", type_="foreignkey")
    op.drop_constraint("fk_model_family_id_model_family", "model", type_="foreignkey")
    op.drop_column("model", "market_identity_status")
    op.drop_column("model", "market_identity_sha256")

    op.drop_index("ix_training_run_market_identity", table_name="training_run")
    op.drop_constraint("ck_training_run_identity_status_consistent", "training_run", type_="check")
    op.drop_constraint("ck_training_run_identity_status", "training_run", type_="check")
    op.drop_constraint("uq_training_run_id_market_identity", "training_run", type_="unique")
    op.drop_constraint("fk_training_run_market_identity_market_definition", "training_run", type_="foreignkey")
    op.drop_column("training_run", "identity_status")
    op.drop_column("training_run", "market_identity_sha256")

    op.drop_constraint("uq_match_id_sport", "match", type_="unique")
    op.drop_index("ix_model_family_market_identity", table_name="model_family")
    op.drop_table("model_family")
    op.drop_index("ix_market_definition_market_code", table_name="market_definition")
    op.drop_index("ix_market_definition_sport_code", table_name="market_definition")
    op.drop_table("market_definition")
