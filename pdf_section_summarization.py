import psycopg2
from pydantic import BaseModel, Field
from vllm import LLM, SamplingParams

# 1. Pydantic schema for section summary
class SectionSummary(BaseModel):
    key_points: list[str] = Field(description="Bullet points of core facts/data in this section")
    summary: str = Field(description="2-3 sentence clear summary of the section content")


# 2. Section Summarizer Class
class SectionSummarizer:
    def __init__(self, db_config: dict, llm_instance: LLM = None, model_path: str = "meta-llama/Meta-Llama-3.1-8B-Instruct"):
        self.db_config = db_config
        # Reuse existing vLLM instance or create new one
        self.llm = llm_instance or LLM(
            model=model_path,
            tensor_parallel_size=1,
            max_model_len=8192
        )
        self.sampling_params = SamplingParams(
            temperature=0.1,
            max_tokens=512,
            guided_json=SectionSummary.model_json_schema()
        )

    def summarize_and_update(self, doc_id: str):
        """Fetch un-summarized sections for a doc, generate summaries, and update DB."""
        conn = psycopg2.connect(**self.db_config)
        cur = conn.cursor()

        # Step A: Fetch sections for the given document
        cur.execute("""
            SELECT section_id, section_name, section_text 
            FROM pdf_document_sections 
            WHERE doc_id = %s AND (section_summary IS NULL OR section_summary = '');
        """, (doc_id,))
        rows = cur.fetchall()

        if not rows:
            print(f"No pending sections to summarize for doc_id: {doc_id}")
            cur.close()
            conn.close()
            return

        # Step B: Batch process summaries via vLLM
        prompts = []
        section_ids = []

        for section_id, section_name, section_text in rows:
            section_ids.append(section_id)
            prompt = f"""<|begin_of_text|><|start_header_id|>system<|end_header_id|>
You are an expert document analyst.
Summarize the following section text concisely.
Return strictly JSON matching the required schema.

Section Title: {section_name}
Section Content:
{section_text}<|eot_id|><|start_header_id|>assistant<|end_header_id|>"""
            prompts.append(prompt)

        # Batch generation with vLLM
        outputs = self.llm.generate(prompts, self.sampling_params)

        # Step C: Update DB with generated summaries
        update_query = """
            UPDATE pdf_document_sections 
            SET section_summary = %s 
            WHERE section_id = %s;
        """

        for sec_id, output in zip(section_ids, outputs):
            summary_json = output.outputs[0].text
            cur.execute(update_query, (summary_json, sec_id))

        conn.commit()
        cur.close()
        conn.close()
        print(f"Successfully summarized and stored {len(rows)} sections for {doc_id}.")

        # ALTER TABLE pdf_document_sections ADD COLUMN IF NOT EXISTS section_summary TEXT;