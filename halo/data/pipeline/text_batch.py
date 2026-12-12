"""Batched raw-text encoding for the offline bake; chat rows keep their renderer."""

from contextlib import contextmanager
from functools import partial
from multiprocessing import get_context

import numpy as np
import pyarrow as pa
from transformers import PreTrainedTokenizerFast

# Initialized only in forked workers; the parent never retains another tokenizer.
_worker_process = None


def supports_text_batch(tokenizer):
    """Custom Python encoding hooks must keep the row path that invokes them."""
    hooks = (
        "__call__",
        "_call_one",
        "_encode_plus",
        "_batch_encode_plus",
        "_switch_to_input_mode",
        "_convert_encoding",
        "_get_padding_truncation_strategies",
        "set_truncation_and_padding",
    )
    return isinstance(tokenizer, PreTrainedTokenizerFast) and all(
        name not in vars(tokenizer)
        and getattr(type(tokenizer), name, None) is getattr(PreTrainedTokenizerFast, name, None)
        for name in hooks
    )


def _initialize_worker(process):
    global _worker_process
    _worker_process = process


def _process_in_worker(batch):
    return _worker_process(batch)


@contextmanager
def text_batch_pool(process, workers):
    """Inherit the loaded tokenizer through fork instead of serializing it per task."""
    with get_context("fork").Pool(workers, initializer=_initialize_worker, initargs=(process,)) as pool:
        yield partial(pool.map, _process_in_worker)


def _encode_texts(texts, backend, cap, eos_id):
    encoded = backend.encode_batch_fast(texts, add_special_tokens=False)
    rows = []
    for encoding in encoded:
        ids = encoding.ids
        if cap is not None and len(ids) > cap:
            del ids[cap:]
        if eos_id is not None:
            ids.append(eos_id)
        if ids:
            # Release each boxed ID list before encoding the rest of the batch into Arrow.
            rows.append(np.asarray(ids, dtype=np.int32))
    ids = pa.array(rows, type=pa.list_(pa.int32()))
    masks = pa.ListArray.from_arrays(ids.offsets, pa.array(np.ones(len(ids.values), dtype=np.int8)))
    return pa.table({"input_ids": ids, "attention_mask": masks})


def build_text_batch_processor(tokenizer, max_length, text_field="text", append_eos=True, truncate=True, workers=1):
    """Encode ordered slices of a map batch against an inherited tokenizer backend."""
    eos_id = tokenizer.eos_token_id if append_eos else None
    cap = (max_length - int(eos_id is not None)) if truncate else None
    split_special_tokens = tokenizer.split_special_tokens

    def process_batch(batch, map_batches=None):
        texts = [text for text in batch.get(text_field, []) if isinstance(text, str) and text]
        backend = tokenizer.backend_tokenizer
        backend.no_truncation()
        backend.no_padding()
        backend.encode_special_tokens = split_special_tokens
        if map_batches is None or len(texts) <= 1:
            return _encode_texts(texts, backend=backend, cap=cap, eos_id=eos_id)
        # Short slices distribute uneven document lengths across workers. Ordered
        # map preserves row order, including when a slice drops every document.
        size = max(1, (len(texts) + 4 * workers - 1) // (4 * workers))
        slices = ({text_field: texts[i : i + size]} for i in range(0, len(texts), size))
        return pa.concat_tables(map_batches(slices))

    return process_batch
