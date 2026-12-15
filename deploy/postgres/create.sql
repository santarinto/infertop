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
RESET ROLE;
