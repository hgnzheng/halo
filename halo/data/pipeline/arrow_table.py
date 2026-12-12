"""Fingerprint bounded in-memory Arrow tables without pickling a second copy."""

import xxhash
from datasets import Dataset


def table_dataset(table):
    digest = xxhash.xxh3_128(table.schema.serialize())
    for col in table.columns:
        digest.update(col.num_chunks.to_bytes(8, "little"))
        for chunk in col.chunks:
            digest.update(f"{len(chunk)}:{chunk.offset}:".encode())
            for buf in chunk.buffers():
                if buf is None:
                    digest.update(b"null")
                else:
                    digest.update(len(buf).to_bytes(8, "little"))
                    digest.update(buf)
    return Dataset(table, fingerprint=digest.hexdigest())
