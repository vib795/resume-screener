import argparse, pathlib, sys
from .models.embedder import Embedder
from .index.store import IndexStore
from .parsing.extract import parse_path
from .parsing.normalize import normalize_and_split
from .utils.io import iter_files
from .utils.pii import mask_pii_if_enabled
from tqdm import tqdm
import sys, time
import os
from .config import SETTINGS

def cmd_index(corpus_dir: str):
    embedder = Embedder(SETTINGS.embedder_model)
    store = IndexStore(embedder=embedder)
    files = list(iter_files(pathlib.Path(corpus_dir)))
    if not files:
        print('No PDFs/DOCX found under', corpus_dir, flush=True)
        return
    count = 0
    start = time.time()
    with tqdm(files, desc='Indexing resumes', unit='file', dynamic_ncols=True, mininterval=0.1, file=sys.stderr) as pbar:
        for p in pbar:
            pbar.set_postfix_str(p.name)
            text, layout = parse_path(p)
            text = mask_pii_if_enabled(text) 
            doc = normalize_and_split(text)
            # doc["filename"] = os.path.basename(p)  # store filename
            doc["filename"] = p.name
            doc["path"] = str(p)  # store full path
            store.add_document(doc, layout)
            count += 1
    store.persist()
    elapsed = time.time() - start
    print(f"Indexed {count} document(s) in {elapsed:.1f}s. Index saved to ./data/index/", flush=True)


def main():
    parser = argparse.ArgumentParser("resumescreener")
    sub = parser.add_subparsers(dest="cmd")

    p_index = sub.add_parser("index", help="Index a corpus directory of PDFs/DOCX")
    p_index.add_argument("corpus_dir")

    args = parser.parse_args()
    if args.cmd == "index":
        cmd_index(args.corpus_dir)
    else:
        parser.print_help()

if __name__ == "__main__":
    main()
