"""Batched, untruncated raw documents for the offline text bake."""

import copy
import logging

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
from datasets import Features

from halo.data.pipeline.coordinated_map import coordinated_map, resolve_map_num_proc
from halo.data.pipeline.rejected_rows import report_rejected_rows
from halo.data.preprocessed.gemma_bulk import map_bulk
from halo.model_loading import tokenizer_backend as backends

logger = logging.getLogger(__name__)

_ID_TYPE = pa.list_(pa.int32())
_ENCODE = {"add_special_tokens": False, "truncation": False, "return_attention_mask": False}


def _native_ids(encoder, texts):
    rows = encoder.encode_batch(texts)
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
    # Keep the HF oracle isolated from any state installed by the compatibility adapter.
    encoder = backends.gigatoken.Tokenizer(copy.deepcopy(tokenizer))
    backends._verify_backend_equivalence(tokenizer, encoder.as_hf())
    # The production entry point bypasses the HF adapter. Check that entry point
    # too, including special-token joins and the batch's document boundaries.
    probes = backends._equivalence_probes(tokenizer)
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


def build_packed_text_batch(tokenizer, text_field, append_eos, include_mask=True):
    eos = tokenizer.eos_token_id if append_eos else None
    encoder = None
    tried = False

    def process(batch):
        nonlocal encoder, tried
        texts = [value for value in batch.get(text_field, ()) if isinstance(value, str) and value]
        if not texts:
            return _finish_ids(pa.array([], type=_ID_TYPE), eos, include_mask)
        if not tried:
            tried = True
            try:
                encoder = _verified_encoder(tokenizer)
                logger.info("Using verified native gigatoken batches for %s", tokenizer.name_or_path)
            except Exception as exc:
                logger.warning("Using batched HF for packed text: %s", exc)
        if encoder is not None:
            try:
                ids = _native_ids(encoder, texts)
            except Exception as exc:
                logger.warning("Switching to batched HF after a gigatoken encoding error: %s", exc)
                encoder = None
        if encoder is None:
            ids = pa.array(tokenizer(texts, **_ENCODE)["input_ids"], type=_ID_TYPE)
        return _finish_ids(ids, eos, include_mask)

    return process


def tokenize_packed_text(dataset, tokenizer, config, split_name, include_attention_mask):
    tokenized = map_bulk(
        dataset, tokenizer, config, include_attention_mask, resolve_map_num_proc(config.num_proc), _finish_ids
    )
    if (
        tokenized is None
        and type(tokenizer).__module__.startswith("transformers.models.gemma.")
        and dataset.format["type"] is None
    ):
        from halo.data.preprocessed.gemma_bpe import map_gemma  # noqa: PLC0415 - only needed for Gemma

        tokenized = map_gemma(
            dataset,
            tokenizer,
            config,
            split_name,
            include_attention_mask,
            resolve_map_num_proc(config.num_proc),
            _finish_ids,
        )
    if tokenized is None:
        schema = {"input_ids": pa.list_(pa.int32())}
        if include_attention_mask:
            schema["attention_mask"] = pa.list_(pa.int8())
        tokenized = coordinated_map(
            dataset,
            build_packed_text_batch(tokenizer, config.text_field, config.append_eos, include_attention_mask),
            desc=f"tokenizing {split_name}",
            num_proc=resolve_map_num_proc(config.num_proc),
            batched=True,
            batch_size=1024,
            features=Features.from_arrow_schema(pa.schema(schema)),
            remove_columns=list(dataset.column_names),
        )
    if not len(tokenized):
        raise ValueError(f"Every example in the '{split_name}' split was dropped during tokenization")
    report_rejected_rows(len(dataset), len(tokenized), f"tokenization of '{split_name}'")
    return tokenized
