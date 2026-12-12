"""Batched, untruncated raw documents for the offline text bake."""

import logging
import os
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
from tokenizers.models import BPE

from halo.data.pipeline.arrow_table import table_dataset
from halo.data.pipeline.coordinated_map import resolve_map_num_proc
from halo.data.pipeline.rejected_rows import report_rejected_rows
from halo.model_loading import tokenizer_backend as backends
from halo.runtime.ranks import is_multi_rank_run

logger = logging.getLogger(__name__)

_ID_TYPE = pa.list_(pa.int32())
_ENCODE = {"add_special_tokens": False, "truncation": False, "return_attention_mask": False}


def _native_ids(encoder, texts, *, parallel=False):
    rows = encoder.encode_batch(texts, parallel=parallel)
    # gigatoken returns ragged numeric buffers. Transfer them through Arrow instead
    # of creating one Python int per token.
    if isinstance(rows, (list, tuple, pa.Array)):
        ids = pa.array(rows, type=_ID_TYPE)
    else:
        import awkward as ak  # noqa: PLC0415 - optional gigatoken dependency

        ids = ak.to_arrow(rows, extensionarray=False).cast(_ID_TYPE)
    if len(ids) != len(texts) or ids.null_count or ids.flatten().null_count:
        raise ValueError("gigatoken returned missing documents or token IDs")
    return ids


def _verified_encoder(tokenizer):
    if backends.gigatoken is None:
        raise ImportError("gigatoken is unavailable")
    # The constructor serializes the backend. No mutable HF state is shared.
    encoder = backends.gigatoken.Tokenizer(tokenizer)
    # Check the production API including joins and document boundaries.
    probes = backends._equivalence_probes(tokenizer)
    probes.extend(["e\u0301  é  👋🏽\r\n", "  0123456789한국어 العربية चु", "a\0b\n\t"])
    probes.extend(f"a{token}b" for token in tokenizer.all_special_tokens)
    expected = [tokenizer(text, **_ENCODE)["input_ids"] for text in probes]
    if _native_ids(encoder, probes).to_pylist() != expected:
        raise ValueError("native encode_batch differs from HF on the probe batch")
    return encoder


def _finish_ids(ids, eos, include_mask):
    if eos is None:
        ids = pc.filter(ids, pc.greater(pc.list_value_length(ids), 0))
    else:
        # Reserve one slot at the end of each document, including a valid text
        # that encoded to zero tokens. Offsets can start above zero on a slice.
        offsets = ids.offsets.to_numpy()
        offsets = offsets - offsets[0] + np.arange(len(offsets), dtype=np.int64)
        values = np.empty(offsets[-1], dtype=np.int32)
        source = ids.flatten().to_numpy()
        values[offsets[1:] - 1] = eos
        # Copy contiguous spans without two token-sized boolean masks.
        ends = offsets.tolist()
        for i, (lo, hi) in enumerate(zip(ends[:-1], ends[1:], strict=True)):
            values[lo : hi - 1] = source[lo - i : hi - 1 - i]
        ids = pa.ListArray.from_arrays(pa.array(offsets, type=pa.int32()), values)
    columns = {"input_ids": ids}
    if include_mask:
        ones = np.ones(len(ids.flatten()), dtype=np.int8)
        columns["attention_mask"] = pa.ListArray.from_arrays(ids.offsets, ones)
    return pa.table(columns)


def _threaded_text(dataset, tokenizer, config, workers, include_mask):
    """One verified, read-only BPE vocabulary shared by the map workers.

    Only plain, bounded Arrow tables can bypass Dataset.map. Indexed views
    and distributed cache readers must keep their original map semantics.
    """
    rayon = os.environ.get("RAYON_NUM_THREADS")
    if (
        workers <= 1
        or not hasattr(os, "sched_getaffinity")
        or workers > len(os.sched_getaffinity(0))
        or backends.gigatoken is None
        or is_multi_rank_run()
        or dataset._indices is not None
        or dataset.format["type"] is not None
        or config.text_field not in dataset.format["columns"]
        or config.text_field not in dataset.column_names
    ):
        return None
    column = dataset.data.column(config.text_field)
    if not pa.types.is_string(column.type) or column.nbytes > 512 << 20 or len(column) > 500000:
        return None
    eos = tokenizer.eos_token_id if config.append_eos else None
    native_pool = rayon == str(workers) or (not rayon and workers == len(os.sched_getaffinity(0)))
    try:
        import awkward as ak  # noqa: PLC0415 - optional native encoder

        encoder = _verified_encoder(tokenizer)

        def encode(piece):
            valid = pc.greater(pc.binary_length(piece), 0)
            if not pc.all(valid).as_py() or piece.null_count:
                piece = pc.filter(piece, valid)
            if not len(piece):
                return _finish_ids(pa.array([], type=_ID_TYPE), eos, include_mask)
            docs = ak.from_arrow(piece.cast(pa.large_string()))
            return _finish_ids(_native_ids(encoder, docs, parallel=native_pool), eos, include_mask)

        # Honor one-thread Rayon settings. Each Python worker then runs a
        # serial native call on a disjoint slice with the same read-only BPE.
        batch = 16384 if native_pool else 1024
        pieces = (chunk.slice(i, batch) for chunk in column.chunks for i in range(0, len(chunk), batch))
        if native_pool:
            tables = list(map(encode, pieces))
        else:
            with ThreadPoolExecutor(max_workers=workers) as pool:
                tables = list(pool.map(encode, pieces))
    except (TypeError, RuntimeError, ValueError, AttributeError, ImportError) as exc:
        logger.warning("Shared encoder unavailable, retrying the original row map: %s", exc)
        return None
    logger.info("Encoded packed text with one verified gigatoken vocabulary and %d workers", workers)
    return table_dataset(pa.concat_tables(tables))


def tokenize_packed_text(dataset, tokenizer, config, split_name, include_attention_mask):
    backend = getattr(tokenizer, "backend_tokenizer", None)
    if (
        not isinstance(getattr(backend, "model", None), BPE)
        or backend.model.dropout
        or backend.truncation is not None
        or backend.padding is not None
        or getattr(tokenizer, "split_special_tokens", False)
        or config.train_on_completions_only
    ):
        return None
    workers = resolve_map_num_proc(config.num_proc)
    tokenized = _threaded_text(dataset, tokenizer, config, workers, include_attention_mask)
    if tokenized is None:
        return None
    if not len(tokenized):
        raise ValueError(f"Every example in the '{split_name}' split was dropped during tokenization")
    report_rejected_rows(len(dataset), len(tokenized), f"tokenization of '{split_name}'")
    return tokenized
