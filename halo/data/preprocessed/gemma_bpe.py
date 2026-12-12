"""Encode Gemma's space-replacement BPE from the live tokenizer's merge rules."""

import ctypes
import hashlib
import json
import logging
import os
import subprocess
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
from datasets import Features

from halo.data.pipeline.coordinated_map import coordinated_dataset_operation
from halo.data.pipeline.map_cache_key import function_cache_id, keyed_by_fingerprint, map_cache_file_name

logger = logging.getLogger(__name__)
_ID_TYPE = pa.list_(pa.int32())
_SOURCE = Path(__file__).with_suffix(".c")


class GemmaBPE:
    def __init__(self, backend, model, added):
        self.backend = backend
        vocab = model["vocab"]
        merges = model["merges"]
        self.initial = np.full(0x110000, -1, dtype=np.int32)
        # A BPE merge straddling a cut must create a vocabulary entry
        # containing that adjacent pair of characters. Use only ASCII left
        # neighbors that start as known symbols (byte fallback goes to HF).
        self.left = np.zeros(256, dtype=np.uint8)
        for word, token_id in vocab.items():
            if len(word) == 1:
                self.initial[ord(word)] = token_id
                if 32 < ord(word) < 127:
                    self.left[ord(word)] = 1
        for word in vocab:
            at = word.find("▁", 1)
            while at >= 0:
                prev = ord(word[at - 1])
                if prev < 128:
                    self.left[prev] = 0
                at = word.find("▁", at + 1)
        self.initial[32] = vocab["▁"]
        self.special = np.zeros(256, dtype=np.uint8)
        for token in added:
            self.special[token["content"].encode()[0]] = 1

        # One native table for the map. A rank stores its order in merges,
        # which need not equal the resulting token ID.
        n = len(merges)
        triples = np.fromiter(
            (token_id for a, b in merges for token_id in (vocab[a], vocab[b], vocab[a + b])),
            np.int32,
            count=3 * n,
        )
        self.rules = np.zeros((1 << (2 * n).bit_length(), 2), dtype=np.uint64)
        # Use the run's scratch volume for both the compiler and its output.
        with tempfile.TemporaryDirectory(prefix="halo-bpe-", dir=os.environ.get("TMPDIR")) as temp:
            lib = Path(temp) / "encoder.so"
            subprocess.run(
                ["cc", "-O3", "-std=c11", "-fPIC", "-shared", str(_SOURCE), "-o", str(lib)],
                capture_output=True,
                check=True,
                env={**os.environ, "TMPDIR": temp},
            )
            self.lib = ctypes.CDLL(str(lib))
        pointer, size, integer = ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int
        self.lib.build_rules.argtypes = [pointer, size, pointer, integer]
        self.lib.build_rules.restype = None
        self.lib.build_rules(self.rules.ctypes.data, len(self.rules) - 1, triples.ctypes.data, n)
        self.lib.encode_rows.argtypes = [
            pointer,
            pointer,
            integer,
            pointer,
            pointer,
            pointer,
            pointer,
            size,
            pointer,
            pointer,
            pointer,
            integer,
        ]
        self.lib.encode_rows.restype = integer

    def encode(self, texts):
        # The C function consumes validated UTF-8, int32 offsets, and dense,
        # non-null strings. Drop the same rejected documents as the scalar map.
        texts = texts.filter(pc.greater(pc.binary_length(texts), 0))
        if texts.nbytes >= np.iinfo(np.int32).max:
            return pa.array(
                [self.backend.encode(t.as_py(), add_special_tokens=False).ids for t in texts], type=_ID_TYPE
            )
        texts = texts.cast(pa.string())
        if not len(texts):
            return pa.array([], type=_ID_TYPE)
        _, offsets_buf, raw = texts.buffers()
        offsets = np.frombuffer(offsets_buf, np.int32, len(texts) + 1, texts.offset * 4)
        begin = int(offsets[0])
        offsets = offsets - begin
        ids = np.empty(int(offsets[-1]), dtype=np.int32)
        bounds = np.empty_like(offsets)
        capacity = min(len(ids), 512)
        while True:
            missing = np.empty((capacity, 3), dtype=np.int32)
            count = self.lib.encode_rows(
                raw.address + begin,
                offsets.ctypes.data,
                len(texts),
                self.initial.ctypes.data,
                self.left.ctypes.data,
                self.special.ctypes.data,
                self.rules.ctypes.data,
                len(self.rules) - 1,
                ids.ctypes.data,
                bounds.ctypes.data,
                missing.ctypes.data,
                capacity,
            )
            if count != -2:
                break
            capacity = min(len(ids), 2 * capacity)
        if count < 0:
            raise MemoryError("cannot allocate BPE segment cache")
        values = ids[: bounds[-1]]
        if count:
            missing = missing[:count]
            view = memoryview(raw).cast("B")[begin:]
            spans = [bytes(view[start:end]).decode() for _, start, end in missing]
            encoded = self.backend.encode_batch_fast(spans, add_special_tokens=False)
            replacements = [row.ids for row in encoded]
            delta = np.cumsum([0, *(len(row) - 1 for row in replacements)])
            bounds = (bounds + delta[np.searchsorted(missing[:, 0], bounds)]).astype(np.int32)
            result = np.empty(bounds[-1], dtype=np.int32)
            src = dst = 0
            for (pos, _, _), row in zip(missing, replacements, strict=True):
                size = pos - src
                result[dst : dst + size] = values[src:pos]
                dst += size
                result[dst : dst + len(row)] = row
                dst += len(row)
                src = pos + 1
            result[dst:] = values[src:]
            values = result
        return pa.ListArray.from_arrays(bounds, values)


def supported_encoder(tokenizer):
    if type(tokenizer).__name__ not in {"GemmaTokenizer", "GemmaTokenizerFast"}:
        return None
    backend = getattr(tokenizer, "backend_tokenizer", None)
    if backend is None:
        return None
    if backend.encode_special_tokens != getattr(tokenizer, "split_special_tokens", False):
        return None
    try:
        raw = backend.to_str().encode()
    except Exception:  # tokenizers cannot serialize custom Python components
        return None
    state = json.loads(raw)
    model = state["model"]
    if (
        model["type"] != "BPE"
        or model.get("dropout")
        or model.get("ignore_merges")
        or model.get("continuing_subword_prefix")
        or model.get("end_of_word_suffix")
        or not model.get("merges")
        or not isinstance(model["merges"][0], list)
        or state["normalizer"] != {"type": "Replace", "pattern": {"String": " "}, "content": "▁"}
        or state["pre_tokenizer"]
        != {
            "type": "Split",
            "pattern": {"String": " "},
            "behavior": "MergedWithPrevious",
            "invert": False,
        }
        or state["padding"]
        or state["truncation"]
        or "▁" not in model["vocab"]
        or any(
            t["normalized"]
            or t["single_word"]
            or t["lstrip"]
            or t["rstrip"]
            or not t["content"]
            or " " in t["content"]
            for t in state["added_tokens"]
        )
        or state["post_processor"] is not None
        and (
            state["post_processor"].get("type") != "TemplateProcessing"
            or state["post_processor"]["single"] != [{"Sequence": {"id": "A", "type_id": 0}}]
        )
    ):
        return None
    try:
        encoder = GemmaBPE(backend, model, state["added_tokens"])
    except (KeyError, OSError, OverflowError, ValueError, subprocess.SubprocessError) as exc:
        logger.warning("Cannot build Gemma BPE tables: %s", exc)
        return None
    return encoder, hashlib.sha256(raw).hexdigest()


def map_gemma(dataset, tokenizer, config, split, include_mask, workers, finish):
    field = config.text_field
    if field not in dataset.column_names or set(dataset.format["columns"]) != set(dataset.column_names):
        return None
    dtype = dataset.data.schema.field(field).type
    if not (pa.types.is_string(dtype) or pa.types.is_large_string(dtype)):
        return None
    built = supported_encoder(tokenizer)
    if built is None:
        return None
    encoder, signature = built
    logger.info("Using shared Gemma BPE merge table with %d CPU threads", workers)
    eos = tokenizer.eos_token_id if config.append_eos else None
    schema = {"input_ids": _ID_TYPE}
    if include_mask:
        schema["attention_mask"] = pa.list_(pa.int8())
    desc = f"tokenizing {split}"
    dataset = keyed_by_fingerprint(dataset)
    key = map_cache_file_name(
        "map",
        map_gemma,
        dataset,
        desc,
        {},
        cache_key_extras={
            "backend": signature,
            "field": field,
            "eos": eos,
            "mask": include_mask,
            "finish": function_cache_id(finish),
            "source": hashlib.sha256(_SOURCE.read_bytes() + Path(__file__).read_bytes()).hexdigest(),
        },
    )

    def run(**kwargs):
        with ThreadPoolExecutor(max_workers=workers) as pool:

            def process(batch):
                column = batch[field]
                chunks = [a.slice(i, 128) for a in column.chunks for i in range(0, len(a), 128)]
                tables = [finish(ids, eos, include_mask) for ids in pool.map(encoder.encode, chunks)]
                return pa.concat_tables(tables) if tables else finish(pa.array([], type=_ID_TYPE), eos, include_mask)

            result = dataset.with_format("arrow").map(
                process,
                batched=True,
                batch_size=min(workers * 256, 8192),
                desc=desc,
                remove_columns=list(dataset.column_names),
                features=Features.from_arrow_schema(pa.schema(schema)),
                new_fingerprint=Path(key).stem.removeprefix("cache-"),
                **kwargs,
            )
        return result.with_format(None)

    return coordinated_dataset_operation(run, dataset, f"map operation ({desc})", 1, key)
