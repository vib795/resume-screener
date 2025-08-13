from pathlib import Path
from typing import Set

def load_boilerplate(path: str) -> Set[str]:
    p = Path(path)
    if not p.exists():
        return set()
    return {line.strip().lower() for line in p.open() if line.strip()}
