"""domain_papers.excluded: keep off-topic links instead of deleting them

Revision ID: 0002
Revises: 0001
"""
from __future__ import annotations

import sqlalchemy as sa
from alembic import op

revision = "0002"
down_revision = "0001"
branch_labels = None
depends_on = None


def upgrade() -> None:
    with op.batch_alter_table("domain_papers", schema=None) as batch_op:
        batch_op.add_column(sa.Column("excluded", sa.String(length=32), nullable=True))
        batch_op.create_index(batch_op.f("ix_domain_papers_excluded"), ["excluded"], unique=False)


def downgrade() -> None:
    with op.batch_alter_table("domain_papers", schema=None) as batch_op:
        batch_op.drop_index(batch_op.f("ix_domain_papers_excluded"))
        batch_op.drop_column("excluded")
