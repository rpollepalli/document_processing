import fitz  # PyMuPDF
import json
import psycopg2
from typing import List
from pydantic import BaseModel, Field
from vllm import LLM, SamplingParams


# 1. Target Schema for Document Description
class DocumentMetadata(BaseModel):
    document_title: str = Field(description="Title or main heading of the document")
    document_type: str = Field(description="e.g., Mortgage Application, Invoice, Clinical Summary, Tax Form")
    domain: str = Field(description="e.g., Real Estate, Finance, Healthcare, Legal")
    primary_intent: str = Field(description="1-sentence description of core document purpose")
    summary: str = Field(description="High-level 3-4 sentence overview of full document")
    key_entities: List[str] = Field(description="Key parties, dates, or identifiers present")


# 2. Main Extraction & Storage Pipeline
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
        # Step A: Sample text directly from PDF
        raw_text_sample = self._sample_pdf_text(pdf_path)

        # Step B: Generate description with LLaMA
        prompt = f"""<|begin_of_text|><|start_header_id|>system<|end_header_id|>
You are an enterprise document processor.
Extract high-level document metadata and a holistic summary from the text sample below.
Return strictly JSON matching the required schema.

Document Sample:
{raw_text_sample}<|eot_id|><|start_header_id|>assistant<|end_header_id|>"""

        outputs = self.llm.generate([prompt], self.sampling_params)
        metadata = DocumentMetadata.model_validate_json(outputs[0].outputs[0].text)

        # Step C: Save directly to database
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