"""CLI: chunk every document in the docs folder, embed it and build the search index.

uv run rag-ingest
"""

from __future__ import annotations

import logging
import time
from collections import Counter

from rag.config import get_settings
from rag.documents import load_corpus
from rag.factory import build_index


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    settings = get_settings()
    start = time.perf_counter()

    chunks = load_corpus(settings.docs_dir, settings.chunk_size, settings.chunk_overlap)
    per_doc = Counter(c.source for c in chunks)
    for source, count in sorted(per_doc.items()):
        print(f"  {source:<40} {count:>3} chunks")

    index = build_index(settings)
    index.build(chunks)
    index.save_chunks(settings.index_dir)
    print(
        f"Indexed {len(chunks)} chunks from {len(per_doc)} documents "
        f"in {time.perf_counter() - start:.1f}s -> {settings.index_dir}"
    )


if __name__ == "__main__":
    main()
