from . import pii_impl
from ..config import SETTINGS

def mask_pii_if_enabled(text: str) -> str:
    if SETTINGS.use_pii_masking:
        return pii_impl.mask(text)
    return text
