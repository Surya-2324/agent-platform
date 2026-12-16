#!/bin/bash
# Runs once, when Postgres first creates the database (after 01_northwind.sql).
# Creates a login for the agent that can ONLY read.
set -e

psql -v ON_ERROR_STOP=1 --username "$POSTGRES_USER" --dbname "$POSTGRES_DB" <<-EOSQL
    CREATE ROLE agent_reader LOGIN PASSWORD '${AGENT_DB_PASSWORD}';
    GRANT CONNECT ON DATABASE ${POSTGRES_DB} TO agent_reader;
    GRANT USAGE ON SCHEMA public TO agent_reader;
    GRANT SELECT ON ALL TABLES IN SCHEMA public TO agent_reader;
    ALTER ROLE agent_reader SET default_transaction_read_only = on;
    ALTER ROLE agent_reader SET statement_timeout = '5s';
EOSQL
