# section_vectorizer.py
import json
import psycopg2
import tiktoken
from sentence_transformers import SentenceTransformer  # Or use OpenAI / vLLM embedding endpoints

# Tokenizer initialization (matching your target embedding model)
tokenizer = tiktoken.get_encoding("cl100k_base")

def recursive_token_chunk(text: str, max_tokens: int = 512, overlap: int = 50) -> list[str]:
    """Splits text into token-bounded passages with sliding window overlap."""
    tokens = tokenizer.encode(text)
    chunks = []
    start = 0
    while start < len(tokens):
        end = min(start + max_tokens, len(tokens))
        chunk_tokens = tokens[start:end]
        chunks.append(tokenizer.decode(chunk_tokens))
        if end == len(tokens):
            break
        start += max_tokens - overlap
    return chunks

def vectorize_and_save_sections(
    doc_id: str,
    db_config: dict,
    embed_model_name: str = "BAAI/bge-small-en-v1.5",
    max_chunk_tokens: int = 400
) -> int:
    """
    Fetches raw section texts, applies section-aware chunking, generates embeddings,
    and inserts chunks into the pgvector table.
    """
    conn = psycopg2.connect(**db_config)
    cursor = conn.cursor()

    # 1. Fetch parent sections extracted in Stage 2
    cursor.execute(
        "SELECT id, section_title, section_text FROM pdf_document_sections WHERE doc_id = %s",
        (doc_id,)
    )
    sections = cursor.fetchall()

    # 2. Load Embedding Model (e.g., SentenceTransformers / HuggingFace)
    embedder = SentenceTransformer(embed_model_name)

    total_chunks = 0

    for section_id, section_title, section_text in sections:
        if not section_text:
            continue

        # 3. Contextual Enrichment: Prepend section metadata breadcrumb to retain hierarchy
        enriched_text = f"Section: {section_title}\nContent:\n{section_text}"
        raw_chunks = recursive_token_chunk(enriched_text, max_tokens=max_chunk_tokens)

        for idx, chunk_content in enumerate(raw_chunks):
            chunk_tokens = len(tokenizer.encode(chunk_content))
            
            # Generate vector embedding
            vector_embedding = embedder.encode(chunk_content).tolist()

            # Insert chunk record into PostgreSQL
            cursor.execute(
                """
                INSERT INTO pdf_section_chunks 
                (doc_id, section_id, chunk_index, chunk_text, token_count, embedding)
                VALUES (%s, %s, %s, %s, %s, %s::vector);
                """,
                (doc_id, section_id, idx, chunk_content, chunk_tokens, str(vector_embedding))
            )
            total_chunks += 1

    conn.commit()
    cursor.close()
    conn.close()

    return total_chunks




#     -- Enable the pgvector extension
# CREATE EXTENSION IF NOT EXISTS vector;

# -- Table to store vector chunks linked to parent sections
# CREATE TABLE IF NOT EXISTS pdf_section_chunks (
#     chunk_id SERIAL PRIMARY KEY,
#     doc_id VARCHAR(255) NOT NULL,
#     section_id INT NOT NULL,
#     chunk_index INT NOT NULL,
#     chunk_text TEXT NOT NULL,
#     token_count INT NOT NULL,
#     embedding vector(1536), -- Dimension matching model (e.g., text-embedding-3-small or bge-m3)
#     created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
#     FOREIGN KEY (doc_id) REFERENCES pdf_document_descriptions(doc_id) ON DELETE CASCADE
# );

# -- Hierarchical HNSW Index for fast approximate nearest-neighbor search
# CREATE INDEX IF NOT EXISTS idx_pdf_chunks_embedding 
# ON pdf_section_chunks USING hnsw (embedding vector_cosine_ops);