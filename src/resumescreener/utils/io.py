import pathlib
from typing import Iterable

DATA_DIRS = ["data", "data/corpus", "data/index"]

def ensure_data_dirs():
    for d in DATA_DIRS:
        pathlib.Path(d).mkdir(parents=True, exist_ok=True)

def iter_files(root: pathlib.Path) -> Iterable[pathlib.Path]:
    for p in root.rglob("*"):
        if p.suffix.lower() in [".pdf", ".docx"]:
            yield p
