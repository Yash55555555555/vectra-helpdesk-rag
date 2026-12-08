-- Runs once, when the database volume is first created.
-- A separate database for the test suite, so tests never touch development data.
CREATE DATABASE vectra_rag_test;
