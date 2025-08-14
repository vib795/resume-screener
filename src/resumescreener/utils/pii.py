# src/resumescreener/utils/pii.py
from __future__ import annotations

import re
from typing import Iterable
from ..config import SETTINGS

# ---------------------------
# Regexes for basic PII
# ---------------------------

# Emails
EMAIL_RX = re.compile(
    r"""
    (?<![\w@])                     # not preceded by word/@
    [A-Z0-9._%+\-]+
    @
    [A-Z0-9.\-]+\.[A-Z]{2,}
    (?![\w@])                      # not followed by word/@
    """,
    re.IGNORECASE | re.VERBOSE,
)

# Phones (various common formats)
PHONE_RX = re.compile(
    r"""
    (?:
        (?:(?:\+?1[\s\-\.]?)?      # optional country code
        \(?\d{3}\)?[\s\-\.]?)      # area code
        \d{3}[\s\-\.]?\d{4}        # local
    )
    """,
    re.VERBOSE,
)

# URLs (http/https + host + optional path)
URL_RX = re.compile(
    r"""
    (?<![\w/])
    https?://
    [^\s/$.?#].[^\s]*              # keep simple; good enough for masking
    """,
    re.IGNORECASE | re.VERBOSE,
)

# Placeholders we insert during masking and want to ignore in scoring
PLACEHOLDER_PATTERN = re.compile(r"\[(EMAIL|PHONE|URL)\]", re.IGNORECASE)


# ---------------------------
# Core maskers
# ---------------------------

def mask_email(text: str) -> str:
    return EMAIL_RX.sub("[EMAIL]", text)

def mask_phone(text: str) -> str:
    return PHONE_RX.sub("[PHONE]", text)

def mask_url(text: str) -> str:
    return URL_RX.sub("[URL]", text)

def mask_pii(text: str) -> str:
    """Apply all PII masks. Order matters a bit: URL first can reduce false email hits."""
    # Mask URL, then email, then phone
    t = mask_url(text)
    t = mask_email(t)
    t = mask_phone(t)
    return t


# ---------------------------
# Public helpers used by app/scorer
# ---------------------------

def mask_pii_if_enabled(text: str) -> str:
    """
    If RESUME_SCREENER_PII_MASKING is enabled, replace emails/phones/urls with
    placeholders. Otherwise, return text unchanged.
    """
    use_masking = getattr(SETTINGS, "use_pii_masking", False)
    return mask_pii(text) if use_masking else text

def remove_placeholders(text: str) -> str:
    """Strip [EMAIL], [PHONE], [URL] so they don't affect similarity."""
    return PLACEHOLDER_PATTERN.sub("", text)

def strip_for_scoring(text: str) -> str:
    """
    Convenience: mask if enabled, then remove placeholders.
    Use this if you want a single call before lexical/semantic scoring.
    """
    return remove_placeholders(mask_pii_if_enabled(text))


# ---------------------------
# (Optional) utilities if you ever want to extend
# ---------------------------

def multi_sub(text: str, patterns: Iterable[re.Pattern], repls: Iterable[str]) -> str:
    """Apply multiple regex substitutions in order."""
    out = text
    for rx, r in zip(patterns, repls):
        out = rx.sub(r, out)
    return out
