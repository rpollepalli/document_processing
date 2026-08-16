import json
import fitz  # PyMuPDF
import pandas as pd
import scispacy
import spacy
from scispacy.linking import EntityLinker
from sqlalchemy import create_engine

# --- DATABASE CONFIGURATION ---
DB_URI = "postgresql+psycopg2://username:password@localhost:5432/your_database_name"


# 1. Initialize Biomedical NLP Pipeline
def load_medical_nlp_pipeline():
  nlp = spacy.load("en_core_sci_sm")
  nlp.add_pipe(
      "scispacy_linker",
      config={
          "resolve_abbreviations": True,
          "linker_name": "umls",
          "threshold": 0.7,
      },
  )
  return nlp


# 2. Extract Text Sections from PDF
def parse_pdf_sections(pdf_path):
  doc = fitz.open(pdf_path)
  sections = []

  for page_num in range(len(doc)):
    page = doc[page_num]
    text = page.get_text("text").strip()
    if text:
      sections.append({"page_number": page_num + 1, "text": text})
  doc.close()
  return sections


# 3. Extraction Engine: Runs NER & Metadata linking
def extract_ner_and_metadata(sections, nlp, db_section_id_map):
  linker = nlp.get_pipe("scispacy_linker")

  ner_records = []
  metadata_records = []

  for sec in sections:
    section_db_id = db_section_id_map.get(sec["page_number"])
    doc = nlp(sec["text"])

    icd_list = []
    rxnorm_list = []

    for entity in doc.ents:
      top_cui, score, canonical_name, tuis = None, None, None, None

      if entity._.kb_ents:
        top_cui, score = entity._.kb_ents[0]
        concept = linker.kb.cui_to_entity[top_cui]
        canonical_name = concept.canonical_name
        tuis = ",".join(concept.types)

        if any(t in tuis for t in ["T047", "T121"]):
          rxnorm_list.append({"concept": canonical_name, "cui": top_cui})

      # Record for section_entities table
      ner_records.append({
          "section_id": section_db_id,
          "entity_text": entity.text,
          "start_char_idx": entity.start_char,
          "end_char_idx": entity.end_char,
          "umls_cui": top_cui,
          "similarity_score": round(score, 4) if score else None,
          "canonical_name": canonical_name,
          "semantic_type_tui": tuis,
      })

    # Record for section_medical_metadata table (Convert dicts/lists to JSON strings for PG JSONB)
    metadata_records.append({
        "section_id": section_db_id,
        "icd10_codes": json.dumps(icd_list),
        "rxnorm_codes": json.dumps(rxnorm_list),
        "summary_flags": json.dumps({"has_entities": len(doc.ents) > 0}),
        "extraction_model": "scispacy_en_core_sci_sm",
    })

  df_ner = pd.DataFrame(ner_records)
  df_meta = pd.DataFrame(metadata_records)

  return df_ner, df_meta


# 4. Ingestion Handler: Writes directly to PostgreSQL
def ingest_to_postgresql(df_ner, df_meta, db_uri):
  engine = create_engine(db_uri)

  # Ingest into section_entities
  if not df_ner.empty:
    df_ner.to_sql(
        name="section_entities",
        con=engine,
        if_exists="append",
        index=False,
        method="multi",  # Batch insertion
    )
    print(f"Successfully inserted {len(df_ner)} rows into 'section_entities'.")

  # Ingest into section_medical_metadata
  if not df_meta.empty:
    df_meta.to_sql(
        name="section_medical_metadata",
        con=engine,
        if_exists="append",
        index=False,
        method="multi",  # Batch insertion
    )
    print(
        f"Successfully inserted {len(df_meta)} rows into"
        " 'section_medical_metadata'."
    )


# --- EXECUTION FLOW ---
if __name__ == "__main__":
  nlp_model = load_medical_nlp_pipeline()

  # 1. Parse local PDF or pass sections
  pdf_sections = [
      {
          "page_number": 1,
          "text": (
              "Patient exhibits severe shortness of breath, acute myocardial"
              " infarction, and type 2 diabetes."
          ),
      },
      {
          "page_number": 2,
          "text": (
              "Administered lisinopril 10mg orally and metformin for glycemic"
              " control."
          ),
      },
  ]

  # 2. Map PDF page numbers to existing PostgreSQL section_ids
  # (These IDs reference pdf_document_sections.section_id)
  section_id_mapping = {1: 101, 2: 102}

  # 3. Process Entities & Metadata
  df_entities, df_metadata = extract_ner_and_metadata(
      pdf_sections, nlp_model, section_id_mapping
  )

  # 4. Ingest into PGSQL database
  ingest_to_postgresql(df_entities, df_metadata, DB_URI)