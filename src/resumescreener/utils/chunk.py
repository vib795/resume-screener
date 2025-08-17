# src/resumescreener/utils/chunk.py
from __future__ import annotations
from typing import List

def word_chunks(text: str, max_tokens: int = 120, stride: int = 60) -> List[str]:
    """
    Simple word-based sliding window chunking.
    For more precise control, use a tokenizer to get token counts.
    """
    words = text.split()
    if not words:
        return []
    out = []
    i = 0
    n = len(words)
    while i < n:
        j = min(i + max_tokens, n)
        out.append(" ".join(words[i:j]))
        if j == n:
            break
        i += stride
    return out
