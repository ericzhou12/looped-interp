"""FineWeb-Edu documents for the activation caches. No model imports, so both environments can use it."""

from __future__ import annotations


def stream_docs(skip: int, n: int, min_chars: int = 200):
    """Documents from the first shard of FineWeb-Edu ``sample/10BT``, in file order.

    The shard (2.15 GB, 726,000 documents) is downloaded once and read locally, one row
    group at a time. Streaming it over HTTP with ``datasets`` stalled on 2026-12-19
    (connections closed by the server, no progress for ten minutes).
    """
    import pyarrow.parquet as pq
    from huggingface_hub import hf_hub_download

    path = hf_hub_download("HuggingFaceFW/fineweb-edu", "sample/10BT/000_00000.parquet", repo_type="dataset")
    f = pq.ParquetFile(path)
    seen = 0
    for g in range(f.metadata.num_row_groups):
        for text in f.read_row_group(g, columns=["text"]).column("text").to_pylist():
            if len(text) < min_chars:
                continue
            if seen >= skip:
                yield text
            seen += 1
            if seen >= skip + n:
                return
