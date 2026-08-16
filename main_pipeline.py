# main_pipeline.py - Complete Master Orchestrator Script
import argparse
import logging
from vllm import LLM

from doc_description_extractor import extract_and_save_description[cite: 1]
from pdf_section_extractor import process_and_save_sections[cite: 1]
from ner_metadata_extractor import extract_and_save_ner_metadata
from section_summarizer import summarize_sections
from section_vectorizer import vectorize_and_save_sections
from structured_section_exporter import export_document_to_json

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")[cite: 1]

class PDFPipelineOrchestrator:
    def __init__(self, db_config: dict, model_path: str = "meta-llama/Meta-Llama-3.1-8B-Instruct"):[cite: 1]
        self.db_config = db_config[cite: 1]
        logging.info("Initializing vLLM model engine on GPU...")[cite: 1]
        self.llm = LLM([cite: 1]
            model=model_path,[cite: 1]
            tensor_parallel_size=1,[cite: 1]
            max_model_len=8192,[cite: 1]
            trust_remote_code=True[cite: 1]
        )

    def run_pipeline(self, pdf_path: str, doc_id: str) -> dict:[cite: 1]
        logging.info(f"Starting pipeline execution for Document ID: {doc_id}")[cite: 1]
        try:
            # STAGE 1: High-Level Document Description[cite: 1]
            doc_meta = extract_and_save_description(
                pdf_path=pdf_path, doc_id=doc_id, llm_instance=self.llm, db_config=self.db_config
            )[cite: 1]

            # STAGE 2: Section Extraction & Bounding Box Segmentation[cite: 1]
            section_count = process_and_save_sections(
                pdf_path=pdf_path, doc_id=doc_id, doc_type=doc_meta.get("document_type", "General"),
                llm_instance=self.llm, db_config=self.db_config
            )[cite: 1]

            # STAGE 3: Named Entity Recognition & Extended Metadata
            ner_data = extract_and_save_ner_metadata(
                pdf_path=pdf_path, doc_id=doc_id, llm_instance=self.llm, db_config=self.db_config
            )

            # STAGE 4: Section Summarization (Populates section_summary JSONB)
            summarized_count = summarize_sections(
                doc_id=doc_id, llm_instance=self.llm, db_config=self.db_config
            )

            # STAGE 5: Hierarchical Chunking & Ingestion into pgvector
            chunk_count = vectorize_and_save_sections(
                doc_id=doc_id, db_config=self.db_config
            )

            # STAGE 6: Export Structured Representation to JSON
            logging.info("Executing Stage 6: Exporting Structured Section JSON Representation...")
            json_output_path = f"outputs/{doc_id}_structured.json"
            structured_json = export_document_to_json(
                doc_id=doc_id, db_config=self.db_config, output_file=json_output_path
            )

            logging.info(f"Pipeline Complete for '{doc_id}'. Generated final structured JSON at '{json_output_path}'.")
            return structured_json

        except Exception as e:
            logging.error(f"Pipeline execution failed for document '{doc_id}': {str(e)}", exc_info=True)[cite: 1]
            raise