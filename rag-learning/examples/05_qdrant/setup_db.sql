-- =====================================================================
-- Setup script for the pgvector example (Lesson 08)
--
-- Run this ONCE as a PostgreSQL superuser (usually 'postgres'):
--
--   psql -U postgres -h localhost -f setup_db.sql
--
-- It creates:
--   1. A database called rag_learning
--   2. A user called rag_user (password: rag_password)
--   3. The pgvector extension in that database
--
-- If you already have a database/user you want to use, skip this script
-- and just put your credentials in .env instead.
-- =====================================================================

-- Create the application user (change the password if you like).
CREATE USER rag_user WITH PASSWORD 'rag_password';

-- Create the database.
CREATE DATABASE rag_learning OWNER rag_user;

-- Connect to the new database (psql only).
\c rag_learning

-- Enable the pgvector extension. This must run inside the database.
CREATE EXTENSION IF NOT EXISTS vector;

-- Verify it worked:
--   SELECT * FROM pg_extension WHERE extname = 'vector';