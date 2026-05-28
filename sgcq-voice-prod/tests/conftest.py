"""
Pytest config compartido.
"""
import os

os.environ.setdefault("SGCQ_ENVIRONMENT", "development")
os.environ.setdefault("SGCQ_LOCAL_MASTER_KEY",
                      "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef")
os.environ.setdefault("SGCQ_AUDIT_SIGNING_KEY", "test-audit-signing-key")
os.environ.setdefault("SGCQ_JWT_SECRET", "test-jwt-secret-for-testing-only-min-32-chars")
os.environ.setdefault("SGCQ_REQUIRE_MTLS", "false")
os.environ.setdefault("SGCQ_KMS_PROVIDER", "local")
