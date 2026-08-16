# structured_section_exporter.py
import json
import logging
import psycopg2

def export_document_to_json(doc_id: str, db_config: dict, output_file: str = None) -> dict:
    """
    Aggregates document descriptions, NER, sections, section summaries,
    and vector chunks into a single unified JSON structure.
    """
    conn = psycopg2.connect(**db_config)
    cursor = conn.cursor()

    # 1. Fetch parent document description
    cursor.execute(
        """
        SELECT doc_id, document_type, core_purpose, target_audience, primary_topics
        FROM pdf_document_descriptions
        WHERE doc_id = %s;
        """,
        (doc_id,)
    )
    doc_row = cursor.fetchone()
    if not doc_row:
        raise ValueError(f"Document ID '{doc_id}' not found in pdf_document_descriptions.")

    doc_data = {
        "doc_id": doc_row[0],
        "document_type": doc_row[1],
        "core_purpose": doc_row[2],
        "target_audience": doc_row[3],
        "primary_topics": doc_row[4]
    }

    # 2. Fetch NER and extended metadata
    cursor.execute(
        "SELECT entities, metadata FROM pdf_document_ner_metadata WHERE doc_id = %s;",
        (doc_id,)
    )
    ner_row = cursor.fetchone()
    if ner_row:
        doc_data["entities"] = ner_row[0]
        doc_data["metadata"] = ner_row[1]
    else:
        doc_data["entities"] = {}
        doc_data["metadata"] = {}

    # 3. Fetch sections with structured section_summary JSONB
    cursor.execute(
        """
        SELECT section_id, doc_type, section_name, page_number, bbox, section_text, section_summary
        FROM pdf_document_sections
        WHERE doc_id = %s
        ORDER BY section_id ASC;
        """,
        (doc_id,)
    )
    sections_rows = cursor.fetchall()

    sections_list = []
    for sec_row in sections_rows:
        sec_id = sec_row[0]
        
        # Fetch associated child vector chunks
        cursor.execute(
            """
            SELECT chunk_id, chunk_index, chunk_text, token_count
            FROM pdf_section_chunks
            WHERE section_id = %s
            ORDER BY chunk_index ASC;
            """,
            (sec_id,)
        )
        chunk_rows = cursor.fetchall()
        
        chunks_list = [
            {
                "chunk_id": c[0],
                "chunk_index": c[1],
                "chunk_text": c[2],
                "token_count": c[3]
            }
            for c in chunk_rows
        ]

        sections_list.append({
            "section_id": sec_id,
            "doc_type": sec_row[1],
            "section_name": sec_row[2],
            "page_number": sec_row[3],
            "bbox": sec_row[4],
            "section_text": sec_row[5],
            "section_summary": sec_row[6],  # Contains executive_summary and key_points
            "chunks": chunks_list
        })

    doc_data["sections"] = sections_list

    cursor.close()
    conn.close()

    # Optional: Save payload directly to a JSON file
    if output_file:
        with open(output_file, "w", encoding="utf-8") as f:
            json.dump(doc_data, f, indent=2, ensure_ascii=False)
        logging.info(f"Structured section JSON saved to: {output_file}")

    return doc_data



#     SAMPLE DATA:
#     {
#   "doc_id": "DOC_2026_001",
#   "document_type": "Technical Architecture Specification",
#   "core_purpose": "Outlines system design for enterprise NLP processing.",
#   "target_audience": "Software Engineers & Solution Architects",
#   "primary_topics": ["vLLM", "PostgreSQL", "pgvector", "NER"],
#   "entities": {
#     "organizations": ["Meta", "PostgreSQL Global Development Group"],
#     "monetary_values": ["$15,000"]
#   },
#   "metadata": {
#     "language": "en",
#     "classification": "Internal Technical Note"
#   },
#   "sections": [
#     {
#       "section_id": 101,
#       "doc_type": "Technical Architecture Specification",
#       "section_name": "Section 3: Database & Vector Storage",
#       "page_number": 4,
#       "bbox": {"x0": 50, "y0": 100, "x1": 550, "y1": 700},
#       "section_text": "The vector database layer utilizes PostgreSQL with the pgvector extension...",
#       "section_summary": {
#         "executive_summary": "Details the adoption of pgvector in PostgreSQL for low-latency vector similarity operations.",
#         "key_points": [
#           "Uses HNSW indexing for approximate nearest neighbor search.",
#           "Decouples section summaries from embedding vectors.",
#           "Links chunk tables via foreign key constraints to parent sections."
#         ]
#       },
#       "chunks": [
#         {
#           "chunk_id": 1001,
#           "chunk_index": 0,
#           "chunk_text": "Section: Section 3: Database & Vector Storage\nContent:\nThe vector database layer utilizes PostgreSQL...",
#           "token_count": 312
#         }
#       ]
#     }
#   ]
# }