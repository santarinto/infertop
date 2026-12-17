-- Bootstrap role, database and schema for infertop.
-- Run as a PostgreSQL superuser. Passwords are set separately; never store them here.
-- If client access uses ~/.pgpass, keep its host spelling identical to pg_service.conf
-- (for example localhost, not 127.0.0.1).
CREATE ROLE infertop LOGIN NOSUPERUSER NOCREATEDB NOCREATEROLE NOREPLICATION NOINHERIT;
CREATE DATABASE infertop OWNER postgres ENCODING 'UTF8';
REVOKE ALL ON DATABASE infertop FROM PUBLIC;
GRANT CONNECT ON DATABASE infertop TO infertop;

\connect infertop
REVOKE ALL ON SCHEMA public FROM PUBLIC;
GRANT USAGE, CREATE ON SCHEMA public TO infertop;

SET ROLE infertop;
CREATE TABLE IF NOT EXISTS runs(
    run_id TEXT PRIMARY KEY,
    meta_mtime_ns BIGINT NOT NULL,
    payload JSONB NOT NULL
);
COMMENT ON TABLE runs IS 'infertop schema_version=2';
CREATE TABLE IF NOT EXISTS hw_facts(
    host TEXT NOT NULL,
    category TEXT NOT NULL,
    metric TEXT NOT NULL,
    value DOUBLE PRECISION NOT NULL,
    unit TEXT NOT NULL,
    device TEXT NOT NULL DEFAULT '',
    payload_bytes BIGINT,
    experiment_id TEXT NOT NULL,
    measured_at TIMESTAMPTZ NOT NULL,
    source_ref TEXT NOT NULL,
    caveat TEXT NOT NULL DEFAULT '',
    extra JSONB NOT NULL DEFAULT '{}'::jsonb,
    CONSTRAINT hw_facts_natural_key UNIQUE NULLS NOT DISTINCT
        (host, experiment_id, category, metric, device, payload_bytes, measured_at)
);
COMMENT ON TABLE hw_facts IS 'infertop hw schema_version=1';
CREATE INDEX IF NOT EXISTS hw_facts_lookup_idx
    ON hw_facts(host, category, experiment_id, device, metric);
RESET ROLE;
