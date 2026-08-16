import fitz  # PyMuPDF
import statistics
from typing import List, Dict, Any


def Calculate_document_baseline(doc: fitz.Document) -> Dict[str, Any]:
    """
    Pass 1: Scans the PDF to establish the baseline body text font size
    and common line height across the entire document dynamically.
    """
    font_sizes = []

    for page in doc:
        page_dict = page.get_text("dict")
        for block in page_dict.get("blocks", []):
            if block.get("type") != 0:
                continue
            for line in block.get("lines", []):
                for span in line.get("spans", []):
                    text = span["text"].strip()
                    if text and len(text) > 3:
                        font_sizes.append(round(span["size"], 1))

    # Fallback default if document is empty/unparseable
    baseline_size = statistics.mode(font_sizes) if font_sizes else 10.0

    return {
        "baseline_font_size": baseline_size,
        "heading_threshold": baseline_size * 1.15  # Text 15% larger than body text
    }


def Is_generic_header(span: Dict[str, Any], text: str, prev_y1: float, stats: Dict[str, Any]) -> bool:
    """
    Evaluates pure visual & spatial heuristics to detect section headers
    without looking at the actual text content.
    """
    clean_text = text.strip()

    # 1. Reject long paragraphs or sentences ending in terminal punctuation
    if len(clean_text) > 80 or len(clean_text.split()) > 12:
        return False
    if clean_text.endswith((".", "?", "!")):
        return False

    font_size = span["size"]
    is_bold = bool(span["flags"] & (1 << 4))
    is_uppercase = clean_text.isupper() and len(clean_text) > 2
    current_y0 = span["bbox"][1]

    # 2. Measure vertical spacing gap before this line
    vertical_gap = current_y0 - prev_y1 if prev_y1 > 0 else 0

    # 3. Apply Heuristic Rule Matrix
    is_larger_font = font_size >= stats["heading_threshold"]
    has_heading_style = is_bold or is_uppercase

    # Header if: (Larger font) OR (Bold/Uppercase AND preceded by vertical spacing gap)
    if is_larger_font and has_heading_style:
        return True
    if has_heading_style and vertical_gap > (stats["baseline_font_size"] * 0.8):
        return True

    return False


def finalize_section(section: Dict[str, Any]) -> Dict[str, Any]:
    """
    Convert a working section buffer into its final output form.
    """
    section["text"] = "\n".join(section["text_buffer"])
    section.pop("text_buffer", None)
    return section


def extract_sections_generic(pdf_path: str, doc_id: str, doc_type: str) -> List[Dict[str, Any]]:
    """
    Generic sectioning algorithm that adapts dynamically to any PDF document layout.
    """
    doc = fitz.open(pdf_path)

    # Step 1: Compute dynamic layout baselines
    doc_stats = Calculate_document_baseline(doc)

    extracted_sections = []
    current_section = {
        "doc_id": doc_id,
        "doc_type": doc_type,
        "section_name": "DOCUMENT_HEADER",
        "page_number": 1,
        "bbox": None,
        "text_buffer": []
    }

    prev_y1 = 0.0  # Track previous line's bottom coordinate

    for page_num in range(len(doc)):
        page = doc[page_num]
        page_dict = page.get_text("dict")

        for block in page_dict.get("blocks", []):
            if block.get("type") != 0:
                continue

            for line in block.get("lines", []):
                for span in line.get("spans", []):
                    text = span["text"].strip()
                    if not text:
                        continue

                    bbox = span["bbox"]

                    # Check dynamic layout rules
                    if Is_generic_header(span, text, prev_y1, doc_stats):
                        if current_section["text_buffer"]:
                            extracted_sections.append(finalize_section(current_section))

                        current_section = {
                            "doc_id": doc_id,
                            "doc_type": doc_type,
                            "section_name": text.rstrip(":"),
                            "page_number": page_num + 1,
                            "bbox": list(bbox),
                            "text_buffer": []
                        }
                    else:
                        current_section["text_buffer"].append(text)
                        if current_section["bbox"] is None:
                            current_section["bbox"] = list(bbox)
                        else:
                            current_section["bbox"][0] = min(current_section["bbox"][0], bbox[0])
                            current_section["bbox"][1] = min(current_section["bbox"][1], bbox[1])
                            current_section["bbox"][2] = max(current_section["bbox"][2], bbox[2])
                            current_section["bbox"][3] = max(current_section["bbox"][3], bbox[3])

                    prev_y1 = bbox[3]  # Update bottom Y coordinate for next iteration

    if current_section["text_buffer"]:
        extracted_sections.append(finalize_section(current_section))

    doc.close()
    return extracted_sections
