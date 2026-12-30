"""add documents.extraction_check: numbers the extraction lost or made up

Revision ID: 0008
Revises: 0007
Create Date: 2026-12-30
"""

from __future__ import annotations

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects.postgresql import JSONB

revision: str = "0008"
down_revision: str | None = "0007"
branch_labels: Sequence[str] | None = None
depends_on: Sequence[str] | None = None


def upgrade() -> None:
    op.add_column(
        "documents", sa.Column("extraction_check", JSONB(none_as_null=True), nullable=True)
    )


def downgrade() -> None:
    op.drop_column("documents", "extraction_check")
