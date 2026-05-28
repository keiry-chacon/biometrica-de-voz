"""initial schema

Revision ID: 0001_initial
Create Date: 2026-05-27
"""
from __future__ import annotations

from alembic import op
import sqlalchemy as sa
from sqlalchemy.dialects.postgresql import JSONB, UUID


revision = "0001_initial"
down_revision = None
branch_labels = None
depends_on = None


def upgrade() -> None:
    # ---------- users ----------
    op.create_table(
        "users",
        sa.Column("id", UUID(as_uuid=True), primary_key=True, server_default=sa.text("gen_random_uuid()")),
        sa.Column("external_id", sa.String(128), nullable=False, unique=True),
        sa.Column("role_code", sa.String(8), nullable=False),
        sa.Column("is_active", sa.Boolean, nullable=False, server_default=sa.text("true")),
        sa.Column("consent_granted", sa.Boolean, nullable=False, server_default=sa.text("false")),
        sa.Column("consent_granted_at", sa.DateTime(timezone=True)),
        sa.Column("consent_document_hash", sa.String(64)),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False, server_default=sa.func.now()),
        sa.Column("updated_at", sa.DateTime(timezone=True), nullable=False, server_default=sa.func.now()),
        sa.Column("deleted_at", sa.DateTime(timezone=True)),
    )
    op.create_index("ix_users_role", "users", ["role_code"])
    op.create_index("ix_users_deleted", "users", ["deleted_at"])

    # ---------- voice_templates ----------
    op.create_table(
        "voice_templates",
        sa.Column("id", UUID(as_uuid=True), primary_key=True, server_default=sa.text("gen_random_uuid()")),
        sa.Column("user_id", UUID(as_uuid=True),
                  sa.ForeignKey("users.id", ondelete="CASCADE"), nullable=False),
        sa.Column("encrypted_centroid", JSONB, nullable=False),
        sa.Column("encrypted_samples", JSONB, nullable=False),
        sa.Column("sample_count", sa.Integer, nullable=False),
        sa.Column("ecapa_model_version", sa.String(32), nullable=False),
        sa.Column("quality_score", sa.Float, nullable=False),
        sa.Column("is_active", sa.Boolean, nullable=False, server_default=sa.text("true")),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False, server_default=sa.func.now()),
        sa.Column("last_used_at", sa.DateTime(timezone=True)),
        sa.Column("deleted_at", sa.DateTime(timezone=True)),
    )
    op.create_index("ix_templates_user_active", "voice_templates", ["user_id", "is_active"])
    op.create_index("ix_templates_deleted", "voice_templates", ["deleted_at"])

    # ---------- decision_log ----------
    op.create_table(
        "decision_log",
        sa.Column("id", UUID(as_uuid=True), primary_key=True, server_default=sa.text("gen_random_uuid()")),
        sa.Column("user_id", UUID(as_uuid=True), sa.ForeignKey("users.id")),
        sa.Column("template_id", UUID(as_uuid=True), sa.ForeignKey("voice_templates.id")),
        sa.Column("decided_at", sa.DateTime(timezone=True), nullable=False, server_default=sa.func.now()),
        sa.Column("outcome", sa.String(32), nullable=False),
        sa.Column("plda_score", sa.Float),
        sa.Column("raw_cosine", sa.Float),
        sa.Column("asnorm_score", sa.Float),
        sa.Column("antispoof_score", sa.Float),
        sa.Column("liveness_snr", sa.Float),
        sa.Column("challenge_text", sa.Text),
        sa.Column("asr_transcript", sa.Text),
        sa.Column("asr_confidence", sa.Float),
        sa.Column("ecapa_model_version", sa.String(32), nullable=False),
        sa.Column("aasist_model_version", sa.String(32), nullable=False),
        sa.Column("plda_model_version", sa.String(32), nullable=False),
        sa.Column("request_id", sa.String(64), nullable=False),
        sa.Column("client_cert_subject", sa.String(256)),
        sa.Column("surgery_session_id", sa.String(64)),
    )
    op.create_index("ix_decisions_user_time", "decision_log", ["user_id", "decided_at"])
    op.create_index("ix_decisions_outcome_time", "decision_log", ["outcome", "decided_at"])
    op.create_index("ix_decisions_request", "decision_log", ["request_id"])
    op.create_index("ix_decisions_surgery", "decision_log", ["surgery_session_id"])

    # ---------- audit_log ----------
    op.create_table(
        "audit_log",
        sa.Column("sequence", sa.Integer, primary_key=True, autoincrement=True),
        sa.Column("timestamp", sa.DateTime(timezone=True), nullable=False),
        sa.Column("actor", sa.String(128), nullable=False),
        sa.Column("action", sa.String(64), nullable=False),
        sa.Column("target", sa.String(128)),
        sa.Column("outcome", sa.String(32), nullable=False),
        sa.Column("payload", JSONB, nullable=False, server_default=sa.text("'{}'::jsonb")),
        sa.Column("prev_hash", sa.String(64), nullable=False),
        sa.Column("entry_hash", sa.String(64), nullable=False, unique=True),
        sa.Column("hmac", sa.String(64), nullable=False),
    )
    op.create_index("ix_audit_timestamp", "audit_log", ["timestamp"])
    op.create_index("ix_audit_actor", "audit_log", ["actor"])
    op.create_index("ix_audit_action", "audit_log", ["action"])
    op.create_index("ix_audit_target", "audit_log", ["target"])

    # APPEND-ONLY enforcement
    op.execute("""
    CREATE OR REPLACE FUNCTION reject_audit_modification() RETURNS trigger AS $$
    BEGIN
        RAISE EXCEPTION 'audit_log is append-only (op=%, role=%)', TG_OP, current_user;
    END;
    $$ LANGUAGE plpgsql;
    """)
    op.execute("""
    CREATE TRIGGER audit_log_no_update BEFORE UPDATE ON audit_log
    FOR EACH ROW EXECUTE FUNCTION reject_audit_modification();
    """)
    op.execute("""
    CREATE TRIGGER audit_log_no_delete BEFORE DELETE ON audit_log
    FOR EACH ROW EXECUTE FUNCTION reject_audit_modification();
    """)
    op.execute("""
    CREATE TRIGGER audit_log_no_truncate BEFORE TRUNCATE ON audit_log
    FOR EACH STATEMENT EXECUTE FUNCTION reject_audit_modification();
    """)

    # ---------- challenges ----------
    op.create_table(
        "challenges",
        sa.Column("id", UUID(as_uuid=True), primary_key=True, server_default=sa.text("gen_random_uuid()")),
        sa.Column("user_id", UUID(as_uuid=True), sa.ForeignKey("users.id"), nullable=False),
        sa.Column("challenge_text", sa.Text, nullable=False),
        sa.Column("ultrasonic_freq_hz", sa.Float, nullable=False),
        sa.Column("ultrasonic_phase", sa.Float, nullable=False),
        sa.Column("issued_at", sa.DateTime(timezone=True), nullable=False, server_default=sa.func.now()),
        sa.Column("expires_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("consumed", sa.Boolean, nullable=False, server_default=sa.text("false")),
    )
    op.create_index("ix_challenges_user", "challenges", ["user_id"])
    op.create_index("ix_challenges_expires", "challenges", ["expires_at"])

    # Partition recommendation (comentado, requiere pg_partman):
    # decision_log y audit_log se vuelven grandes. En operación real,
    # particionar por mes mejora retención y purge.


def downgrade() -> None:
    op.execute("DROP TRIGGER IF EXISTS audit_log_no_update ON audit_log")
    op.execute("DROP TRIGGER IF EXISTS audit_log_no_delete ON audit_log")
    op.execute("DROP TRIGGER IF EXISTS audit_log_no_truncate ON audit_log")
    op.execute("DROP FUNCTION IF EXISTS reject_audit_modification")
    op.drop_table("challenges")
    op.drop_table("audit_log")
    op.drop_table("decision_log")
    op.drop_table("voice_templates")
    op.drop_table("users")
