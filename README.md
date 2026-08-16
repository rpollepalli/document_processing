# PDF Document Descriptions

## Overview

This project extracts high-level metadata and summaries from PDF documents using a local LLM (vLLM + Meta-Llama-3.1-8B-Instruct) and stores the results in a PostgreSQL `jsonb` table.

## Requirements

- PostgreSQL 12+ (for `JSONB` support)
- Python 3.10+
- A CUDA-capable GPU is strongly recommended for vLLM

```bash
# Core PDF + DB + LLM dependencies
pip install pymupdf psycopg2-binary pydantic vllm

# Or build psycopg2 from source (requires libpq-dev / PostgreSQL client)
# pip install pymupdf psycopg2 pydantic vllm
```

## Database Schema

```sql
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

## Python Pipeline

`doc_description_extractor.py` runs the full workflow: sample text from a PDF, prompt a local LLM for structured JSON metadata, and upsert the result into the `pdf_document_descriptions` table.

```python
import fitz  # PyMuPDF
import json
import psycopg2
from typing import List
from pydantic import BaseModel, Field
from vllm import LLM, SamplingParams


class DocumentMetadata(BaseModel):
    document_title: str = Field(description="Title or main heading of the document")
    document_type: str = Field(description="e.g., Mortgage Application, Invoice, Clinical Summary, Tax Form")
    domain: str = Field(description="e.g., Real Estate, Finance, Healthcare, Legal")
    primary_intent: str = Field(description="1-sentence description of core document purpose")
    summary: str = Field(description="High-level 3-4 sentence overview of full document")
    key_entities: List[str] = Field(description="Key parties, dates, or identifiers present")


class DocumentDescriptionPipeline:
    def __init__(self, db_config: dict, model_path: str = "meta-llama/Meta-Llama-3.1-8B-Instruct"):
        self.db_config = db_config
        self.llm = LLM(
            model=model_path,
            tensor_parallel_size=1,
            max_model_len=8192
        )
        self.sampling_params = SamplingParams(
            temperature=0.1,
            max_tokens=1024,
            guided_json=DocumentMetadata.model_json_schema()
        )

    def _sample_pdf_text(self, pdf_path: str, max_pages: int = 4) -> str:
        """Reads key pages directly from raw PDF file."""
        doc = fitz.open(pdf_path)
        total_pages = len(doc)

        pages_to_read = list(range(min(max_pages, total_pages)))
        if total_pages > max_pages and (total_pages - 1) not in pages_to_read:
            pages_to_read.append(total_pages - 1)

        extracted_text = []
        for p_num in pages_to_read:
            text = doc[p_num].get_text("text").strip()
            if text:
                extracted_text.append(f"--- PAGE {p_num + 1} OF {total_pages} ---\n{text}")

        doc.close()
        return "\n\n".join(extracted_text)

    def process_and_save(self, doc_id: str, pdf_path: str) -> DocumentMetadata:
        raw_text_sample = self._sample_pdf_text(pdf_path)

        prompt = f"""<|begin_of_text|><|start_header_id|>system<|end_header_id|>

You are an enterprise document processor.
Extract high-level document metadata and a holistic summary from the text sample below.
Return strictly JSON matching the required schema.

Document Sample:
{raw_text_sample}<|eot_id|><|start_header_id|>assistant<|end_header_id|>
"""

        outputs = self.llm.generate([prompt], self.sampling_params)
        metadata = DocumentMetadata.model_validate_json(outputs[0].outputs[0].text)

        conn = psycopg2.connect(**self.db_config)
        cur = conn.cursor()

        insert_query = """
        INSERT INTO pdf_document_descriptions (
            doc_id, document_title, document_type, domain, primary_intent, summary, key_entities
        ) VALUES (%s, %s, %s, %s, %s, %s, %s)
        ON CONFLICT (doc_id) DO UPDATE SET
            document_title = EXCLUDED.document_title,
            document_type = EXCLUDED.document_type,
            domain = EXCLUDED.domain,
            primary_intent = EXCLUDED.primary_intent,
            summary = EXCLUDED.summary,
            key_entities = EXCLUDED.key_entities;
        """

        cur.execute(insert_query, (
            doc_id,
            metadata.document_title,
            metadata.document_type,
            metadata.domain,
            metadata.primary_intent,
            metadata.summary,
            json.dumps(metadata.key_entities)
        ))

        conn.commit()
        cur.close()
        conn.close()

        return metadata
```

## Usage Example

```python
from doc_description_extractor import DocumentDescriptionPipeline

db_config = {
    "dbname": "your_db",
    "user": "your_user",
    "password": "your_password",
    "host": "localhost",
    "port": "5432"
}

pipeline = DocumentDescriptionPipeline(db_config, model_path="meta-llama/Meta-Llama-3.1-8B-Instruct")
metadata = pipeline.process_and_save("doc_001", "path/to/document.pdf")
print(metadata.model_dump_json(indent=2))
```

## PDF Section Extractor

`pdf_section_extractor.py` provides a layout-based sectioning heuristic. It scans a PDF, computes a dynamic baseline body font size, and detects candidate section headers using font size, bold/uppercase styling, and vertical spacing.

```python
from pdf_section_extractor import extract_sections_generic

sections = extract_sections_generic(
    "path/to/document.pdf",
    doc_id="doc_001",
    doc_type="contract"
)
for section in sections:
    print(section["section_name"], section["page_number"])
```

This is useful for splitting a long document into logical chunks before passing specific sections to `DocumentDescriptionPipeline`.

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
- The prompt in `doc_description_extractor.py` uses the Meta-Llama-3 special-token format (`<|begin_of_text|>`, `<|start_header_id|>`, `<|end_header_id|>`, `<|eot_id|>`). Adjust it if you use a different model or tokenizer.
