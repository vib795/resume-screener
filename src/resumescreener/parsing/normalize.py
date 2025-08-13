import re
from typing import Dict, List
import hashlib

HEADER_PATTERNS = [r"education", r"experience", r"skills", r"projects", r"certifications", r"summary"]
HEADER_RE = re.compile(r"^(?:" + "|".join(HEADER_PATTERNS) + r")\b", re.I)

def normalize_text(t: str) -> str:
    t = t.replace("\u00AD", "")  # soft hyphen
    t = re.sub(r"\s+", " ", t)
    t = t.strip()
    return t

def split_sections(t: str) -> Dict[str, str]:
    # naive split by headers on their own line
    lines = [l.strip() for l in t.splitlines() if l.strip()]
    sections = {}
    current = "body"
    buf: List[str] = []
    for l in lines:
        if HEADER_RE.match(l.lower()):
            if buf:
                sections[current] = "\n".join(buf).strip()
                buf = []
            current = l.lower().split()[0]
        else:
            buf.append(l)
    if buf:
        sections[current] = "\n".join(buf).strip()
    return sections

def split_bullets(section_text: str) -> list:
    # split on bullet-like separators
    bullets = re.split(r"\n[-•*]\s+|\s*\u2022\s*", section_text)
    # fallback split sentences
    out = []
    for b in bullets:
        out.extend(re.split(r"(?<=[.!?])\s+", b))
    return [x.strip() for x in out if len(x.strip()) > 0]

def normalize_and_split(t: str) -> Dict:
    t = normalize_text(t)
    sections = split_sections(t)
    bullets = {k: split_bullets(v) for k, v in sections.items()}
    return {"text": t, "sections": sections, "bullets": bullets}

def normalized_hash(t: str) -> str:
    # aggressive but safe normalization for exact-dup detection
    # lower, collapse whitespace, strip punctuation-like chars
    s = " ".join(t.lower().split())
    return hashlib.sha1(s.encode("utf-8")).hexdigest()
