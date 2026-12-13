"""Build packed-text ID lists directly from native BPE batches."""

import ctypes
import logging
import subprocess
import tempfile
from concurrent.futures import ThreadPoolExecutor
from functools import cache
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc

from halo.model_loading import tokenizer_backend as backends

logger = logging.getLogger(__name__)
_INT_MAX = np.iinfo(np.int32).max


@cache
def _library():
    """The dynamic loader holds the mapping after the private build directory is removed."""
    with tempfile.TemporaryDirectory() as folder:
        source = Path(__file__).with_name("scatter.c")
        shared = Path(folder) / "scatter.so"
        subprocess.run(["cc", "-O2", "-std=c99", "-shared", "-fPIC", str(source), "-o", str(shared)], check=True)
        lib = ctypes.CDLL(str(shared))
        copy = lib.scatter
        copy.argtypes = [
            np.ctypeslib.ndpointer(dtype, ndim=dim, flags="C_CONTIGUOUS, ALIGNED")
            for dtype, dim in ((np.uint32, 2), (np.intp, 1), (np.int32, 1), (np.int32, 1))
        ] + [ctypes.c_size_t] * 2
        copy.restype = None
        vector = np.ctypeslib.ndpointer(np.int32, ndim=1, flags="C_CONTIGUOUS, ALIGNED")
        order = np.ctypeslib.ndpointer(np.int64, ndim=1, flags="C_CONTIGUOUS, ALIGNED")
        lib.plan.argtypes = [vector, order, ctypes.c_int32, ctypes.c_int32, vector, vector]
        lib.plan.restype = ctypes.c_int32
        return lib


def _scatter():
    return _library().scatter


def plan_bins(lengths, order, capacity):
    """Reuse the encoder's library for an Arrow-sorted block. Never compile just to pack."""
    if not _library.cache_info().currsize or not 0 < capacity <= _INT_MAX:
        return None
    n = len(lengths)
    if not 0 < n < _INT_MAX or len(order) != n or lengths.dtype != np.int32 or order.dtype != np.int64:
        return None
    indices = np.empty(n, np.int32)
    bounds = np.zeros(n + 1, np.int32)
    count = _library().plan(lengths, order, n, capacity, indices, bounds)
    if count == -1:
        raise MemoryError("Cannot allocate packing workspace")
    if count < 0:
        raise ValueError("Invalid document index")
    return indices[: bounds[count]], bounds[: count + 1]


def _groups(sizes, budget=16 << 20):
    """Keep UTF-8 lengths within a factor of two and bound the input bytes per native call."""
    order = np.argsort(sizes)
    sorted_sizes = sizes[order]
    stop = len(order)
    while stop:
        width = int(sizes[order[stop - 1]])
        start = max(0, stop - max(1, budget // width))
        start = max(start, sorted_sizes.searchsorted((width + 1) // 2))
        yield order[start:stop]
        stop = start


def encode_batches(column, encoder, eos, workers, *, byte_fallback=False):
    """Encode untruncated documents, then scatter just the valid prefixes in input order."""
    keep = pc.greater(pc.binary_length(column), 0)
    if column.null_count or not pc.all(keep).as_py():
        column = pc.filter(column, keep)
    if not len(column):
        return pa.array([], type=pa.list_(pa.int32()))
    sizes = pc.binary_length(column).to_numpy()
    suffix = [] if eos is None else [eos]

    def encode(rows):
        # BytesSource borrows these bytes. Materialize only this group,
        # without decoding UTF-8 into Python str or joining Arrow chunks.
        texts = [
            bytes(buffers[c][a:b])
            for c, a, b in zip(chunks[rows].tolist(), starts[rows].tolist(), ends[rows].tolist(), strict=True)
        ]
        source = backends.gigatoken.BytesSource(texts)
        ids, lengths = encoder.encode_batch_padded(source, 0, suffix=suffix, parallel=not byte_fallback)
        if (
            ids.ndim != 2
            or ids.shape[0] != len(rows)
            or lengths.shape != rows.shape
            or not ids.flags.c_contiguous
            or ids.dtype != np.uint32
            or lengths.dtype != np.int64
        ):
            raise ValueError("Invalid native batch")
        if lengths.min() < 0 or lengths.max() > ids.shape[1] or (ids.size and ids.max() > _INT_MAX):
            raise ValueError("Invalid ID or length")
        counts[rows] = lengths
        return rows, ids

    def restore(batch):
        rows, ids = batch
        # argsort partitions all row indices exactly once. Counts above
        # bound each copy by its source width and its output interval.
        copy(ids, rows, offsets, values, len(rows), ids.shape[1])

    counts = np.empty(len(column), dtype=np.int64)
    # SentencePiece releases the GIL per call. Small batches spread the
    # long rows across workers. Byte-level BPE shares one native pool.
    budget = (4 if byte_fallback else 16) << 20
    producers = workers if byte_fallback else min(workers, 8)
    with ThreadPoolExecutor(max_workers=producers) as pool:
        pending = pool.submit(_scatter)
        buffers = [memoryview(c.buffers()[2]) if len(c) else None for c in column.chunks]
        chunks = np.repeat(np.arange(column.num_chunks), [len(c) for c in column.chunks])
        starts = np.concatenate([np.frombuffer(c.buffers()[1], np.int32, len(c), 4 * c.offset) for c in column.chunks])
        ends = starts + sizes
        batches = list(pool.map(encode, _groups(sizes, budget)))

        try:
            copy = pending.result()
        except (OSError, subprocess.CalledProcessError) as exc:
            logger.warning("Native copy unavailable, retrying with Arrow: %s", exc)
            return None
        offsets = np.empty(len(counts) + 1, dtype=np.int32)
        offsets[0] = 0
        if counts.sum() > _INT_MAX:
            raise ValueError("Token offsets exceed int32")
        np.cumsum(counts, out=offsets[1:])
        values = np.empty(offsets[-1], dtype=np.int32)
        list(pool.map(restore, batches))
    ids = pa.ListArray.from_arrays(offsets, values)
    return ids if eos is not None else pc.filter(ids, counts > 0)
