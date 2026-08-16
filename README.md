# PDF Document Descriptions Schema

## Overview

This README documents the PostgreSQL schema for storing AI-generated descriptions of PDF documents.

## Requirements

This schema uses PostgreSQL features (`JSONB` data type). Use one of the following Python packages to connect to PostgreSQL:

```bash
# Recommended: pre-compiled binary (no Postgres dev headers required)
pip install psycopg2-binary

# OR: source build (requires libpq-dev / postgresql-client)
pip install psycopg2

# Optional: SQLAlchemy for ORM-style queries
pip install sqlalchemy
```

## SQL DDL

```sql
-- Drop existing table (optional; remove this line in production)
-- DROP TABLE IF EXISTS pdf_document_descriptions;

CREATE TABLE IF NOT EXISTS pdf_document_descriptions (
    doc_id VARCHAR(64) PRIMARY KEY,
    document_title VARCHAR(255) NOT NULL,
    document_type VARCHAR(64) NOT NULL,
    domain VARCHAR(64) NOT NULL,
    primary_intent TEXT NOT NULL,
    summary TEXT NOT NULL,
    key_entities JSONB DEFAULT '[]'::jsonb,
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);

-- Index for fast queries by domain or document type
CREATE INDEX idx_doc_desc_type_domain ON pdf_document_descriptions(document_type, domain);
```

## Column Descriptions

| Column           | Type        | Description                                                   |
|------------------|-------------|---------------------------------------------------------------|
| `doc_id`         | VARCHAR(64) | Unique document identifier (primary key).                     |
| `document_title` | VARCHAR(255)| Human-readable title of the PDF.                              |
| `document_type`  | VARCHAR(64) | Category of document (e.g., `report`, `invoice`, `contract`). |
| `domain`         | VARCHAR(64) | Business/technical domain (e.g., `finance`, `legal`).         |
| `primary_intent` | TEXT        | Main purpose or intent of the document.                       |
| `summary`        | TEXT        | Short summary of the document content.                        |
| `key_entities`   | JSONB       | List of entities extracted from the document (default `[]`).  |
| `created_at`     | TIMESTAMP   | Timestamp when the record was created.                        |

## Notes

- `JSONB` requires PostgreSQL 9.4+.
- The composite index on `(document_type, domain)` is optimal for filtering by type and domain together; consider a separate `GIN` index on `key_entities` if you plan to search inside it.
