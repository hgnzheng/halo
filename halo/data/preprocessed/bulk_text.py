"""Single-rank raw text encoding from Arrow strings through gigatoken's native batch API."""

import json
import logging
import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
from datasets import DatasetDict

from halo.data.pipeline.arrow_table import table_dataset
from halo.data.pipeline.coordinated_map import dataset_num_proc_override, resolve_map_num_proc
from halo.data.pipeline.rejected_rows import report_rejected_rows
from halo.data.preprocessed.dense_batches import encode_batches
from halo.data.preprocessed.parquet_strings import read_strings
from halo.model_loading import tokenizer_backend as backends
from halo.runtime.ranks import is_multi_rank_run, launcher_global_world_size

logger = logging.getLogger(__name__)


def _eligible(tokenizer, config):
    workers = resolve_map_num_proc(config.num_proc)
    return (
        not config.is_vlm
        and not config.train_on_completions_only
        and not is_multi_rank_run()
        and launcher_global_world_size() == 1
        and hasattr(os, "sched_getaffinity")
        and 1 < workers <= len(os.sched_getaffinity(0))
        and os.environ.get("RAYON_NUM_THREADS") == str(workers)
        and backends.supports_bulk_text(tokenizer)
    )


def load_local(config):
    """Read a complete local TokenizersBackend serialization without rebuilding its vocabulary in Python."""
    if config.trust_remote_code or config.is_vlm or config.train_on_completions_only:
        return None
    path = Path(config.model_name_or_path)
    spec = path / "tokenizer_config.json"
    file = path / "tokenizer.json"
    if not spec.is_file() or not file.is_file():
        return None
    options = json.loads(spec.read_text())
    if (
        options.get("tokenizer_class") != "TokenizersBackend"
        or options.get("backend") != "tokenizers"
        or set(options)
        - {
            "backend",
            "tokenizer_class",
            "pad_token",
            "bos_token",
            "eos_token",
            "extra_special_tokens",
            "processor_class",
            "response_template",
            "model_max_length",
        }
        or (path / "special_tokens_map.json").exists()
        or (path / "added_tokens.json").exists()
        or (path / "chat_templates").exists()
    ):
        return None
    from transformers import PreTrainedTokenizerFast  # noqa: PLC0415

    template = path / "chat_template.jinja"
    if template.is_file():
        options["chat_template"] = template.read_text()
    tokenizer = PreTrainedTokenizerFast(tokenizer_file=str(file), name_or_path=str(path), **options)
    if not backends.supports_bulk_text(tokenizer):
        return None
    return tokenizer


def read_local(args):
    """Only parallelize bounded, local corpora with an explicit CPU budget."""
    workers = dataset_num_proc_override()
    path = args.input
    if (
        not workers
        or workers < 2
        or is_multi_rank_run()
        or launcher_global_world_size() != 1
        or args.test_size
        or not str(path).endswith(".parquet")
        or not os.path.isfile(path)
        or not hasattr(os, "sched_getaffinity")
        or workers > len(os.sched_getaffinity(0))
    ):
        return None
    with pa.memory_map(str(path)) as source, pq.ParquetFile(source) as reader:
        schema = reader.schema_arrow
        if schema.metadata or any(f.metadata or not pa.types.is_string(f.type) for f in schema):
            return None
        size = sum(reader.metadata.row_group(i).total_byte_size for i in range(reader.num_row_groups))
        if not 16 << 20 <= size <= 512 << 20 or not 0 < reader.metadata.num_rows <= 500000:
            return None
        table = read_strings(reader, source, workers)
    if table is not None:
        return DatasetDict(train=table_dataset(table))
    return None


def _native_ids(encoder, strings, parallel):
    """Widen only row offsets. The UTF-8 payload stays in its original Arrow buffer."""
    import awkward as ak  # noqa: PLC0415 - optional gigatoken dependency

    offsets, data = strings.buffers()[1:]
    starts = np.frombuffer(offsets, np.int32, count=len(strings) + 1, offset=strings.offset * 4)
    aligned = starts.astype(np.int64) - starts[0]
    buf = data.slice(int(starts[0]), int(aligned[-1]))
    docs = pa.Array.from_buffers(pa.large_string(), len(strings), [None, pa.py_buffer(aligned), buf])
    rows = encoder.encode_batch(ak.from_arrow(docs), parallel=parallel)
    ids = ak.to_arrow(rows, extensionarray=False)
    if len(ids) != len(strings) or ids.null_count or ids.values.null_count or ids.values.type != pa.uint32():
        raise ValueError("Invalid native token array")
    return ids


def _finish(ids, eos):
    if eos is None:
        ids = pc.filter(ids, pc.greater(pc.list_value_length(ids), 0))
    offsets = ids.offsets.to_numpy()
    offsets = (offsets - offsets[0]).astype(np.int32)
    source = ids.flatten().to_numpy()
    if len(source) and source.max() > np.iinfo(np.int32).max:
        raise ValueError("Token ID outside signed int32")
    values = source.view(np.int32)
    if eos is not None:
        # Copy each span to its final address once. Write EOS on the same
        # cache line, without a second token-sized allocation or scatter.
        offsets += np.arange(len(offsets), dtype=np.int32)
        values = np.frombuffer(pa.allocate_buffer(int(offsets[-1]) * 4), dtype=np.int32)
        lo = 0
        for i, hi in enumerate(offsets[1:].tolist()):
            values[lo : hi - 1] = source[lo - i : hi - i - 1]
            values[hi - 1] = eos
            lo = hi
    return pa.ListArray.from_arrays(offsets, values)


def _encode(column, encoder, eos, include_mask, workers, byte_fallback):
    # SentencePiece releases the GIL for a serial native batch. The byte-level
    # BPE backend parallelizes better across a larger batch in its own pool.
    size = 1024 if byte_fallback else 65536

    def batches():
        for i in range(0, len(column), size):
            piece = column.slice(i, size)
            yield piece.chunk(0) if piece.num_chunks == 1 else piece.combine_chunks()

    def encode(strings):
        keep = pc.greater(pc.binary_length(strings), 0)
        if strings.null_count or not pc.all(keep).as_py():
            strings = pc.filter(strings, keep)
        if not len(strings):
            return pa.array([], type=pa.list_(pa.int32()))
        return _finish(_native_ids(encoder, strings, parallel=not byte_fallback), eos)

    dense = None
    if column.nbytes >= 16 << 20:
        dense = encode_batches(column, encoder, eos, workers, byte_fallback=byte_fallback)
    if dense is not None:
        arrays = [dense]
    elif byte_fallback:
        with ThreadPoolExecutor(max_workers=workers) as pool:
            arrays = list(pool.map(encode, batches()))
    else:
        arrays = list(map(encode, batches()))
    columns = {"input_ids": pa.chunked_array(arrays)}
    if include_mask:
        mask = pa.array(np.ones(max(len(a.values) for a in arrays), dtype=np.int8))
        columns["attention_mask"] = pa.chunked_array(
            [pa.ListArray.from_arrays(a.offsets, mask.slice(0, len(a.values))) for a in arrays]
        )
    return pa.table(columns)


def _exact(column, tokenizer, eos, include_mask):
    """Recompute every document with the original HF tokenizer, including preceding successful chunks."""
    tables = []
    for start in range(0, len(column), 256):
        texts = [s for s in column.slice(start, 256).to_pylist() if s]
        if texts:
            rows = tokenizer(texts, add_special_tokens=False, truncation=False, return_attention_mask=False)[
                "input_ids"
            ]
            if eos is not None:
                for ids in rows:
                    ids.append(eos)
            rows = [ids for ids in rows if ids]
            data = {"input_ids": pa.array(rows, type=pa.list_(pa.int32()))}
            if include_mask:
                ids = data["input_ids"]
                data["attention_mask"] = pa.ListArray.from_arrays(ids.offsets, np.ones(len(ids.values), dtype=np.int8))
            tables.append(pa.table(data))
    return pa.concat_tables(tables) if tables else pa.table({})


def encode_text(dataset, tokenizer, config, split, include_mask, *, reference_ids=None):
    """An admission run supplies every independent HF row, including EOS. Never keep a prefix on failure."""
    field = config.text_field
    if (
        not len(dataset)
        or dataset._indices is not None
        or dataset.format["type"] is not None
        or field not in dataset.format["columns"]
        or {"input_ids", "attention_mask"}.intersection(dataset.column_names)
        or not _eligible(tokenizer, config)
    ):
        return None
    column = dataset.data.column(field)
    if not pa.types.is_string(column.type) or column.nbytes > 512 << 20 or len(column) > 500000:
        return None
    eos = tokenizer.eos_token_id if config.append_eos else None
    try:
        encoder = backends.bulk_encoder(tokenizer)
        table = _encode(
            column,
            encoder,
            eos,
            include_mask,
            resolve_map_num_proc(config.num_proc),
            tokenizer.backend_tokenizer.model.byte_fallback,
        )
        if reference_ids is not None and not table.column("input_ids").equals(reference_ids):
            raise ValueError("Native token IDs or document boundaries diverged from HF")
        logger.info("Encoded %d documents with native gigatoken batches", len(table))
    except (ImportError, RuntimeError, TypeError, ValueError, AttributeError, pa.ArrowException) as exc:
        logger.warning("Retrying the entire split with HF: %s", exc)
        table = _exact(column, tokenizer, eos, include_mask)
        if reference_ids is not None and (not len(table) or not table.column("input_ids").equals(reference_ids)):
            raise ValueError("Reference rows disagree with the HF fallback") from exc
    if not len(table):
        raise ValueError(f"Every example in the '{split}' split was dropped during tokenization")
    report_rejected_rows(len(dataset), len(table), f"tokenization of '{split}'")
    return table_dataset(table)
