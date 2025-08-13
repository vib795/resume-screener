from typing import Tuple
import fitz  # PyMuPDF
import io

def parse_pdf(f) -> Tuple[str, dict]:
    # f: BytesIO or file-like
    data = f.read()
    doc = fitz.open(stream=data, filetype="pdf")
    text = []
    layout = {
        "page_count": len(doc),
        "fonts": {},
        "margins": []
    }
    for page in doc:
        text.append(page.get_text("text"))
        # basic margin proxy via page rects
        rect = page.rect
        layout["margins"].append((rect.x0, rect.y0, rect.x1, rect.y1))
        for block in page.get_text("dict")["blocks"]:
            for line in block.get("lines", []):
                for span in line.get("spans", []):
                    font = span.get("font", "?")
                    layout["fonts"][font] = layout["fonts"].get(font, 0) + 1
    return "\n".join(text), layout
