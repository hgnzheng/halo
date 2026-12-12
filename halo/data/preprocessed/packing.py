"""Best-fit decreasing packing of raw input_ids in one TRL packing block."""

import inspect
from bisect import bisect_left, insort
from collections import defaultdict, deque

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
from datasets import Dataset
from trl.data_utils import _pack_bfd

from halo.data.pipeline.arrow_table import table_dataset
from halo.runtime.ranks import is_multi_rank_run

# The rows TRL's ``pack_dataset`` packs as one unit: its batched map leaves ``batch_size`` at the datasets default.
PACK_BATCH_ROWS = inspect.signature(Dataset.map).parameters["batch_size"].default


def pack_in_memory(rows, config):
    """Keep bounded raw ID buffers in this process, with TRL's exact map boundaries."""
    if (
        config.mode != "text"
        or config.packing_strategy != "bfd"
        or rows.column_names != ["input_ids"]
        or rows._indices is not None
        or rows.cache_files
        or rows.format["type"] is not None
        or rows.format["columns"] != ["input_ids"]
        or not len(rows)
        or rows.data.nbytes > 512 << 20
        or is_multi_rank_run()
    ):
        return None
    source = rows.data.table
    tables = [
        pack_bfd(source.slice(start, PACK_BATCH_ROWS), config.max_length)
        for start in range(0, len(rows), PACK_BATCH_ROWS)
    ]
    return table_dataset(pa.concat_tables(tables))


def pack_bfd(examples, seq_length):
    # General training examples can carry labels, parallel columns or nulls.
    if examples.column_names != ["input_ids"] or examples["input_ids"].type != pa.list_(pa.int32()):
        return _pack_bfd(examples, seq_length, on_seq_length_overflow="truncate")
    column = examples["input_ids"]
    ids = column.chunk(0) if column.num_chunks == 1 else column.combine_chunks()
    if ids.null_count or ids.flatten().null_count or seq_length < 1:
        return _pack_bfd(examples, seq_length, on_seq_length_overflow="truncate")

    offsets = ids.offsets.to_numpy()
    lengths = np.minimum(np.diff(offsets), seq_length)
    # Use TRL's Arrow sort, including its ordering of equal-length documents.
    order = pc.make_struct(lengths, np.arange(len(ids))).sort("descending", by=0).field(1)
    free = []
    by_space = defaultdict(deque)
    bins = []
    for index in order.to_pylist():
        length = int(lengths[index])
        if length == 0:
            break
        pos = bisect_left(free, length)
        if pos == len(free):
            slot = []
            bins.append(slot)
            space = seq_length
        else:
            space = free[pos]
            slot = by_space[space].popleft()
            if not by_space[space]:
                free.pop(pos)
        slot.append(index)
        remaining = space - length
        if remaining:
            if not by_space[remaining]:
                insort(free, remaining)
            by_space[remaining].append(slot)

    if not bins:
        return _pack_bfd(examples, seq_length, on_seq_length_overflow="truncate")

    # Copy each retained prefix directly into its final bin. Overlength tails
    # never enter a temporary flattened or reordered token buffer.
    indices = [index for slot in bins for index in slot]
    sizes = lengths[indices]
    starts = np.empty(len(sizes) + 1, np.int64)
    starts[0] = 0
    np.cumsum(sizes, out=starts[1:])
    # Offsets still refer to the original child array, including for a sliced input.
    packed = pa.ListViewArray.from_arrays(offsets[indices], sizes, ids.values).flatten()
    boundaries = np.cumsum([0] + [len(slot) for slot in bins], dtype=np.int32)
    return pa.table(
        {
            "input_ids": pa.ListArray.from_arrays(starts[boundaries].astype(np.int32), packed),
            "seq_lengths": pa.ListArray.from_arrays(boundaries, sizes),
        }
    )
