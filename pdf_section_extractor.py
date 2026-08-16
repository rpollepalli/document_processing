import fitz  # PyMuPDF
import statistics
from typing import List, Dict, Any


def Calculate_document_baseline(doc: fitz.Document) -> Dict[str, Any]:
    """
    Pass 1: Scans the PDF to establish the baseline body text font size 
    and common line height across the entire document dynamically.
    """
    Font_sizes = []
    
    for page in doc:
        Page_dict = page.get_text("dict")
        for block in page_dict.get("blocks", []):
            if block.get("type") != 0:
                continue
            for line in block.get("lines", []):
                for span in line.get("spans", []):
                    Text = span["text"].strip()
                    if text and len(text) > 3:
                        Font_sizes.append(round(span["size"], 1))
                        
    # Fallback default if document is empty/unparseable
    Baseline_size = statistics.mode(font_sizes) if font_sizes else 10.0
    
    return {
        "baseline_font_size": baseline_size,
        "heading_threshold": baseline_size * 1.15  # Text 15% larger than body text
    }


def Is_generic_header(span: Dict[str, Any], text: str, prev_y1: float, stats: Dict[str, Any]) -> bool:
    """
    Evaluates pure visual & spatial heuristics to detect section headers 
    without looking at the actual text content.
    """
    Clean_text = text.strip()
    
    # 1. Reject long paragraphs or sentences ending in terminal punctuation
    if len(clean_text) > 80 or len(clean_text.split()) > 12:
        Return False
    If clean_text.endswith((".", "?", "!")):
        Return False

    Font_size = span["size"]
    Is_bold = bool(span["flags"] & (1 << 4))
    Is_uppercase = clean_text.isupper() and len(clean_text) > 2
    Current_y0 = span["bbox"][1]
    
    # 2. Measure vertical spacing gap before this line
    Vertical_gap = current_y0 - prev_y1 if prev_y1 > 0 else 0

    # 3. Apply Heuristic Rule Matrix
    Is_larger_font = font_size >= stats["heading_threshold"]
    Has_heading_style = is_bold or is_uppercase
    
    # Header if: (Larger font) OR (Bold/Uppercase AND preceded by vertical spacing gap)
    If is_larger_font and has_heading_style:
        Return True
    If has_heading_style and vertical_gap > (stats["baseline_font_size"] * 0.8):
        Return True

    Return False


Def extract_sections_generic(pdf_path: str, doc_id: str, doc_type: str) -> List[Dict[str, Any]]:
    """
    Generic sectioning algorithm that adapts dynamically to any PDF document layout.
    """
    Doc = fitz.open(pdf_path)
    
    # Step 1: Compute dynamic layout baselines
    Doc_stats = calculate_document_baseline(doc)
    
    Extracted_sections = []
    Current_section = {
        "doc_id": doc_id,
        "doc_type": doc_type,
        "section_name": "DOCUMENT_HEADER",
        "page_number": 1,
        "bbox": None,
        "text_buffer": []
    }
    
    Prev_y1 = 0.0  # Track previous line's bottom coordinate

    For page_num in range(len(doc)):
        Page = doc[page_num]
        Page_dict = page.get_text("dict")
        
        For block in page_dict.get("blocks", []):
            If block.get("type") != 0:
                Continue
                
            For line in block.get("lines", []):
                Line_bbox = line["bbox"]
                
                For span in line.get("spans", []):
                    Text = span["text"].strip()
                    If not text:
                        Continue
                        
                    Bbox = span["bbox"]
                    
                    # Check dynamic layout rules
                    If is_generic_header(span, text, prev_y1, doc_stats):
                        If current_section["text_buffer"]:
                            Extracted_sections.append(finalize_section(current_section))
                            
                        Current_section = {
                            "doc_id": doc_id,
                            "doc_type": doc_type,
                            "section_name": text.rstrip(":"),
                            "page_number": page_num + 1,
                            "bbox": list(bbox),
                            "text_buffer": []
                        }
                    Else:
                        Current_section["text_buffer"].append(text)
                        If current_section["bbox"] is None:
                            Current_section["bbox"] = list(bbox)
                        Else:
                            Current_section["bbox"][0] = min(current_section["bbox"][0], bbox[0])
                            Current_section["bbox"][1] = min(current_section["bbox"][1], bbox[1])
                            Current_section["bbox"][2] = max(current_section["bbox"][2], bbox[2])
                            Current_section["bbox"][3] = max(current_section["bbox"][3], bbox[3])
                            
                    Prev_y1 = bbox[3]  # Update bottom Y coordinate for next iteration

    If current_section["text_buffer"]:
        Extracted_sections.append(finalize_section(current_section))

    Doc.close()
    Return extracted_sections
