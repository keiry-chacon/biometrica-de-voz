-- ============================================================================
-- SGCQ Voice Biometrics — Postgres init
-- ============================================================================
-- Se ejecuta UNA SOLA VEZ cuando el volumen está vacío. Crea extensiones,
-- el usuario aplicativo, y los triggers de inmutabilidad del audit log.
--
-- IMPORTANTE: Las tablas las crea Alembic (migraciones versionadas).
-- Este script solo prepara el entorno.
-- ============================================================================

CREATE EXTENSION IF NOT EXISTS pgcrypto;          -- gen_random_uuid, crypt
CREATE EXTENSION IF NOT EXISTS pg_trgm;           -- búsquedas por similitud
CREATE EXTENSION IF NOT EXISTS btree_gin;         -- índices sobre JSONB

-- Append-only enforcement para audit_log
-- ----------------------------------------------------------------------------
-- Ningún rol (incluyendo superuser via app) puede actualizar/borrar entradas.
-- Si se necesita rotación, se hace por archivo offline y truncado controlado.
CREATE OR REPLACE FUNCTION reject_audit_modification()
RETURNS trigger AS $$
BEGIN
    RAISE EXCEPTION 'audit_log is append-only (operation: %, user: %)',
        TG_OP, current_user;
END;
$$ LANGUAGE plpgsql;

-- Se conecta a las tablas cuando existan (post-migration).
-- En entornos reales, ejecutar manualmente tras `alembic upgrade head`:
--
--   CREATE TRIGGER audit_log_no_update
--   BEFORE UPDATE ON audit_log
--   FOR EACH ROW EXECUTE FUNCTION reject_audit_modification();
--
--   CREATE TRIGGER audit_log_no_delete
--   BEFORE DELETE ON audit_log
--   FOR EACH ROW EXECUTE FUNCTION reject_audit_modification();

-- Roles
-- ----------------------------------------------------------------------------
-- App user con privilegios mínimos. NO superuser. NO CREATEDB.
-- En producción se crea via Terraform/Helm, con password de Vault.
DO $$
BEGIN
    IF NOT EXISTS (SELECT FROM pg_roles WHERE rolname = 'sgcq_app') THEN
        CREATE ROLE sgcq_app WITH LOGIN PASSWORD 'changeme_in_prod';
    END IF;
END
$$;

GRANT CONNECT ON DATABASE sgcq_voice TO sgcq_app;
