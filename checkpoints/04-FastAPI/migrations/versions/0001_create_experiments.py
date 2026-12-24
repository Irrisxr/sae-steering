"""Create the experiments table."""

import sqlalchemy as sa
from alembic import op

revision = "0001"
down_revision = None


def upgrade() -> None:
    op.create_table(
        "experiments",
        sa.Column("id", sa.String(32), primary_key=True),
        sa.Column("dataset_version", sa.String(64), nullable=False),
        sa.Column("owner", sa.String(128), nullable=False),
        sa.Column("status", sa.String(16), nullable=False),
        sa.Column("info", sa.JSON(), nullable=False),
        sa.Column("prompt_ids", sa.JSON(), nullable=False),
        sa.Column("metrics", sa.JSON(none_as_null=True)),
        sa.CheckConstraint(
            "status IN ('running', 'completed', 'failed')", name="experiment_status"
        ),
    )
    op.create_index("ix_experiments_dataset_version", "experiments", ["dataset_version"])


def downgrade() -> None:
    op.drop_index("ix_experiments_dataset_version", table_name="experiments")
    op.drop_table("experiments")
