import json
import psycopg2
from pydantic import BaseModel, Field
from vllm import LLM, SamplingParams

# Schema for Section Summary
class SectionSummary(BaseModel):
    key_points: list[str] = Field(description="Bullet points of key facts and figures in this section")
    summary: str = Field(description="2-3 sentence overview of section content")


class DocumentSectionProcessor:
    def __init__(self, db_config: dict, llm_instance: LLM):
        self.db_config = db_config
        self.llm = llm_instance
        self.summary_params = SamplingParams(
            temperature=0.1,
            max_tokens=512,
            guided_json=SectionSummary.model_json_schema()
        )

    def process_sections_end_to_end(self, pdf_path: str, doc_id: str, doc_type: str):
        # 1. Segment sections using PyMuPDF visual/spatial heuristics
        raw_sections = extract_sections_generic(pdf_path, doc_id, doc_type)

        if not raw_sections:
            print(f"No sections found in {pdf_path}")
            return []

        # 2. Build summarization prompts for all extracted sections
        prompts = []
        for sec in raw_sections:
            prompt = f"""<|begin_of_text|><|start_header_id|>system<|end_header_id|>
You are an expert document analyst.
Summarize the section text below into JSON matching the schema.

Section Name: {sec['section_name']}
Content:
{sec['section_text']}<|eot_id|><|start_header_id|>assistant<|end_header_id|>"""
            prompts.append(prompt)

        # 3. Batch generate summaries in a single vLLM pass
        outputs = self.llm.generate(prompts, self.summary_params)

        # 4. Attach summaries to section objects
        for i, output in enumerate(outputs):
            raw_sections[i]["section_summary"] = json.loads(output.outputs[0].text)

        # 5. Persist fully processed sections into DB in one transaction
        conn = psycopg2.connect(**self.db_config)
        cur = conn.cursor()

        insert_query = """
        INSERT INTO pdf_document_sections (
            doc_id, doc_type, section_name, page_number, bbox, section_text, section_summary
        ) VALUES (%s, %s, %s, %s, %s, %s, %s);
        """

        for sec in raw_sections:
            cur.execute(insert_query, (
                sec["doc_id"],
                sec["doc_type"],
                sec["section_name"],
                sec["page_number"],
                json.dumps(sec["bbox"]),
                sec["section_text"],
                json.dumps(sec["section_summary"])
            ))

        conn.commit()
        cur.close()
        conn.close()

        print(f"Segmented, summarized, and saved {len(raw_sections)} sections for {doc_id}.")
        return raw_sections



#         CREATE TABLE IF NOT EXISTS pdf_document_sections (
#     section_id SERIAL PRIMARY KEY,
#     doc_id VARCHAR(255) NOT NULL REFERENCES pdf_document_descriptions(doc_id) ON DELETE CASCADE,
#     doc_type VARCHAR(100) NOT NULL,
#     section_name TEXT NOT NULL,
#     page_number INT NOT NULL,
#     bbox JSONB,
#     section_text TEXT NOT NULL,
#     section_summary JSONB NOT NULL, -- Key points & structured summary combined
#     created_at TIMESTAMP WITH TIME ZONE DEFAULT CURRENT_TIMESTAMP
# );

# CREATE INDEX IF NOT EXISTS idx_sections_doc_id ON pdf_document_sections(doc_id);