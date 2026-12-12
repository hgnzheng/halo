"""Local Gemma packed text. Fork after loading the encoder and pass only row ranges to workers."""

import json
import logging
import mmap
import multiprocessing as mp
import os
from concurrent.futures import ThreadPoolExecutor
from contextvars import ContextVar
from pathlib import Path
from weakref import WeakKeyDictionary, ref

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
import xxhash
from datasets import Dataset
from tokenizers import models
from transformers import GemmaTokenizer

from halo.data.pipeline.text_batch import text_batch_pool
from halo.model_loading import tokenizer_backend as backends
from halo.runtime.ranks import launcher_global_world_size

logger = logging.getLogger(__name__)
_IDS = pa.list_(pa.int32())
# The bake API loads the tokenizer and corpus separately. Keep native handles out of
# tokenizer attributes so datasets can still serialize and fingerprint the tokenizer.
_pending = ContextVar("gemma_text_tokenizer", default=None)
_ready = WeakKeyDictionary()


def _prepare_encoder(tokenizer):
    # Start the Arrow bridge while the native reader decompresses the corpus.
    import awkward  # noqa: F401, PLC0415

    raw = tokenizer.backend_tokenizer.to_str()
    return raw, backends.gigatoken.Tokenizer.from_json(raw)


def load_local_gemma(config):
    """Use the serialized Rust backend for a local text bake with Gemma's native pipeline."""
    path = Path(config.model_name_or_path)
    if config.is_vlm or config.mode != "text" or not config.pack_sequences or config.tokenizer_backend != "hf":
        return None
    spec = path / "tokenizer_config.json"
    file = path / "tokenizer.json"
    if not spec.is_file() or not file.is_file():
        return None
    options = json.loads(spec.read_text())
    if (
        options.get("tokenizer_class") != "GemmaTokenizer"
        or options.get("processor_class") != "Gemma4Processor"
        or options.get("backend") != "tokenizers"
        or {
            "auto_map",
            "added_tokens_decoder",
            "tokenizer_file",
            "tokenizer_object",
            "vocab",
            "merges",
            "name_or_path",
        }.intersection(options)
        or (path / "added_tokens.json").exists()
        or (path / "special_tokens_map.json").exists()
    ):
        return None
    template = path / "chat_template.jinja"
    if template.is_file():
        options["chat_template"] = template.read_text()
    tokenizer = GemmaTokenizer(tokenizer_file=str(file), name_or_path=str(path), **options)
    if not _compatible(tokenizer):
        return None
    if backends.gigatoken is not None and launcher_global_world_size() == 1:
        _pending.set(ref(tokenizer))
    return tokenizer


def local_strings(path):
    """Read a small, flat Parquet corpus once without materializing a second datasets cache file."""
    if not str(path).endswith(".parquet") or not os.path.isfile(path):
        return None
    with pq.ParquetFile(path, memory_map=True) as reader:
        schema = reader.schema_arrow
        if schema.metadata or any(f.metadata for f in schema) or not all(pa.types.is_string(t) for t in schema.types):
            return None
        size = sum(reader.metadata.row_group(i).total_byte_size for i in range(reader.num_row_groups))
        if not 0 < size <= 1024**3:
            return None
        pending = _pending.get()
        _pending.set(None)
        tokenizer = pending() if pending is not None else None
        if tokenizer is None or size < 16 * 1024**2:
            table = pa.Table.from_batches(reader.iter_batches(batch_size=4096), schema=schema)
        else:
            # A single Arrow read releases the GIL through decompression. Join before forking.
            with ThreadPoolExecutor(max_workers=1) as pool:
                read = pool.submit(reader.read)
                try:
                    _ready[tokenizer] = _prepare_encoder(tokenizer)
                except (ImportError, RuntimeError, TypeError, ValueError) as exc:
                    logger.debug("Gemma encoder preload failed: %s", exc)
                table = read.result()
    # Include offsets, nulls, field order and every byte. Equal-size views can have different text.
    digest = xxhash.xxh3_128(schema.serialize())
    for column in table.columns:
        for chunk in column.chunks:
            for buf in chunk.buffers():
                if buf is not None:
                    digest.update(len(buf).to_bytes(8, "little"))
                    digest.update(buf)
    return Dataset(table, fingerprint=digest.hexdigest())


def _compatible(tokenizer):
    if type(tokenizer) is not GemmaTokenizer or tokenizer.split_special_tokens:
        return False
    b = tokenizer.backend_tokenizer
    m = b.model
    if not isinstance(m, models.BPE) or b.encode_special_tokens or b.padding or b.truncation:
        return False
    if m.dropout or m.ignore_merges or m.continuing_subword_prefix or m.end_of_word_suffix or not m.byte_fallback:
        return False
    if b.normalizer is None or b.pre_tokenizer is None:
        return False
    return (
        json.loads(b.normalizer.__getstate__()) == {"type": "Replace", "pattern": {"String": " "}, "content": "▁"}
        and json.loads(b.pre_tokenizer.__getstate__())
        == {"type": "Split", "pattern": {"String": " "}, "behavior": "MergedWithPrevious", "invert": False}
        and all(
            t.special and not (t.single_word or t.lstrip or t.rstrip or t.normalized or " " in t.content)
            for t in b.get_added_tokens_decoder().values()
        )
    )


def _bulk_ids(encoder, texts, replace_spaces):
    import awkward as ak  # noqa: PLC0415 - optional gigatoken dependency

    # The split looks for literal spaces *after* this replacement. No prefix, stripping or whitespace folding.
    if replace_spaces:
        texts = pc.replace_substring(texts, pattern=" ", replacement="▁")
    # Rebase sliced buffers. Awkward expects int64 offsets and the exact byte range for each batch.
    offsets, data = texts.buffers()[1:]
    dtype = np.int64 if pa.types.is_large_string(texts.type) else np.int32
    starts = np.frombuffer(offsets, dtype=dtype, count=len(texts) + 1, offset=texts.offset * np.dtype(dtype).itemsize)
    aligned = starts.astype(np.int64) - starts[0]
    buf = data.slice(int(starts[0]), int(aligned[-1]))
    strings = pa.Array.from_buffers(pa.large_string(), len(texts), [None, pa.py_buffer(aligned), buf])
    batch = ak.from_arrow(strings)
    encoded = encoder.encode_batch(batch, parallel=False)
    ids = ak.to_arrow(encoded, extensionarray=False).cast(_IDS)
    if len(ids) != len(texts) or ids.null_count or ids.values.null_count:
        raise ValueError("Invalid document boundaries in Gemma batch")
    return ids


def _shared(count, dtype):
    return np.frombuffer(mmap.mmap(-1, count * np.dtype(dtype).itemsize), dtype=dtype)


def map_bulk(dataset, tokenizer, config, include_mask, workers, finish):
    """Use inherited Arrow buffers and one ordered, disjoint result region per task on a single rank."""
    field = config.text_field
    if (
        workers < 2
        or "fork" not in mp.get_all_start_methods()
        or launcher_global_world_size() != 1
        or os.environ.get("TOKENIZERS_PARALLELISM", "").lower() not in ("false", "off", "no", "0")
        or backends.gigatoken is None
        or dataset._indices is not None
        or dataset.format["type"] is not None
        or field not in dataset.format["columns"]
        or not _compatible(tokenizer)
    ):
        return None
    col = dataset.data.column(field)
    if not (pa.types.is_string(col.type) or pa.types.is_large_string(col.type)) or col.nbytes > 1024**3:
        return None
    try:
        raw = tokenizer.backend_tokenizer.to_str()
        # The caller can change the tokenizer between loading and encoding.
        snapshot, encoder = _ready.pop(tokenizer, (None, None))
        if snapshot != raw:
            encoder = backends.gigatoken.Tokenizer.from_json(raw)
        special = [t.content for t in tokenizer.backend_tokenizer.get_added_tokens_decoder().values()]
        probes = ["", "  a  b\r\n\t▁", "漢字🙂\x00", "x".join(special), *special]
        expected = [e.ids for e in tokenizer.backend_tokenizer.encode_batch_fast(probes, add_special_tokens=False)]
        # Require the Python-normalized batch to match. Use raw Arrow bytes only
        # when the native encoder reproduces that same space rule on its own.
        batch = pa.array(probes)
        if _bulk_ids(encoder, batch, True).to_pylist() != expected:
            raise ValueError("Gemma normalization or special token mismatch")
        replace_spaces = _bulk_ids(encoder, batch, False).to_pylist() != expected
    except (ImportError, RuntimeError, ValueError, TypeError, pa.ArrowException) as exc:
        logger.warning("Gemma bulk encoding unavailable: %s", exc)
        return None
    eos = tokenizer.eos_token_id if config.append_eos else None
    # Each byte produces at most one ID (a space becomes one known symbol). Keep room for EOS per row.
    lengths = pc.fill_null(pc.binary_length(col), 0).to_numpy()
    bounds = np.zeros(len(col) + 1, dtype=np.int64)
    np.cumsum(lengths.astype(np.int64) + 1, out=bounds[1:])
    values = _shared(int(bounds[-1]), np.int32)
    offsets = _shared(len(col) * 2, np.int32)
    step = max(1, min(1024, (len(col) + workers * 3 - 1) // (workers * 3)))

    def encode(start):
        n = min(step, len(col) - start)
        view = col.slice(start, n)
        strings = view.chunk(0) if view.num_chunks == 1 else view.combine_chunks()
        if strings.null_count or (lengths[start : start + n] == 0).any():
            strings = pc.filter(strings, pc.greater(pc.binary_length(strings), 0))
        if not len(strings):
            return 0, 0
        ids = _bulk_ids(encoder, strings, replace_spaces)
        ids = finish(ids, eos, False).column(0).chunk(0)
        count = len(ids.values)
        pos = bounds[start]
        if count > bounds[start + n] - pos:
            raise ValueError("Gemma encoding exceeded its byte bound")
        values[pos : pos + count] = ids.values.to_numpy()
        offsets[2 * start : 2 * start + len(ids) + 1] = ids.offsets.to_numpy()
        return len(ids), count

    starts = range(0, len(col), step)
    with text_batch_pool(encode, min(workers, len(starts))) as run:
        sizes = run(starts, chunksize=1)
    tables = []
    # Arrow arrays are immutable. Every mask can borrow a prefix of the same buffer.
    if include_mask:
        mask = pa.array(np.ones(max(count for _, count in sizes), dtype=np.int8))
    for i, (rows, count) in zip(starts, sizes, strict=True):
        if rows:
            splits = offsets[2 * i : 2 * i + rows + 1]
            arrays = {"input_ids": pa.ListArray.from_arrays(splits, values[bounds[i] : bounds[i] + count])}
            if include_mask:
                arrays["attention_mask"] = pa.ListArray.from_arrays(splits, mask.slice(0, count))
            tables.append(pa.table(arrays))
    if not tables:
        return Dataset(finish(pa.array([], type=_IDS), eos, include_mask))
    key = xxhash.xxh3_128(raw.encode())
    key.update(json.dumps([dataset._fingerprint, field, eos, include_mask]).encode())
    logger.info("Encoded %d Gemma documents with inherited gigatoken workers", len(col))
    return Dataset(pa.concat_tables(tables), fingerprint=key.hexdigest())
