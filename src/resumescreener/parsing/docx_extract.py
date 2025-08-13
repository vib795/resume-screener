from typing import Tuple
from docx import Document
import io

def parse_docx(f) -> Tuple[str, dict]:
    # f: BytesIO or file-like
    if not hasattr(f, 'read'):
        file_bytes = f.read()
    else:
        file_bytes = f.read()
    bio = io.BytesIO(file_bytes)
    doc = Document(bio)
    text = []
    for p in doc.paragraphs:
        text.append(p.text)
    # very light layout
    layout = {
        "styles": [p.style.name if p.style else None for p in doc.paragraphs]
    }
    return "\n".join(text), layout
