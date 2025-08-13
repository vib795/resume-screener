from typing import Tuple
import io
from . import pdf_extract, docx_extract

def parse_file(file_bytes: bytes, content_type: str) -> Tuple[str, dict]:
    if content_type == "application/pdf":
        return pdf_extract.parse_pdf(io.BytesIO(file_bytes))
    elif content_type == "application/vnd.openxmlformats-officedocument.wordprocessingml.document":
        return docx_extract.parse_docx(io.BytesIO(file_bytes))
    else:
        raise ValueError("Unsupported content type")

def parse_path(path) -> Tuple[str, dict]:
    p = str(path).lower()
    if p.endswith(".pdf"):
        return pdf_extract.parse_pdf(path.open("rb"))
    elif p.endswith(".docx"):
        return docx_extract.parse_docx(path.open("rb"))
    else:
        raise ValueError("Unsupported file extension")
