"""Native BPE batch and Arrow packing equivalence on non-contiguous input."""

from types import SimpleNamespace

import numpy as np
import pyarrow as pa
import pytest
from datasets import Dataset
from tokenizers import Tokenizer, models, pre_tokenizers
from trl.data_utils import pack_dataset

from halo.data.preprocessed import dense_batches
from halo.data.preprocessed.packing import pack_in_memory


def _encoder():
    gigatoken = pytest.importorskip("gigatoken")
    byte_level = pre_tokenizers.ByteLevel(add_prefix_space=False)
    vocab = {char: i for i, char in enumerate(sorted(byte_level.alphabet()))}
    vocab["ab"] = len(vocab)
    tokenizer = Tokenizer(models.BPE(vocab, [("a", "b")]))
    tokenizer.pre_tokenizer = byte_level
    return tokenizer, gigatoken.Tokenizer.from_json(tokenizer.to_str())


@pytest.mark.parametrize("eos", [None, 0, 123])
def test_native_scatter_respects_sliced_utf8_and_document_order(eos):
    tokenizer, encoder = _encoder()
    strings = ["ab", "α\x00🙂", "a" * 150, " ", "ab", "e\u0301", "\n", "a" * 300]
    chunks = [pa.array(["skip", *strings, "ignore"]).slice(1, len(strings)), pa.array([], pa.string())]
    column = pa.chunked_array([*chunks, pa.array([None, "", "ab"])])
    got = dense_batches.encode_batches(column, encoder, eos, 3)
    expected = [tokenizer.encode(s).ids + ([] if eos is None else [eos]) for s in [*strings, "ab"]]
    assert got.type == pa.list_(pa.int32())
    assert got.to_pylist() == expected


def test_unavailable_compiler_requests_arrow_retry(monkeypatch):
    _, encoder = _encoder()

    def unavailable():
        raise FileNotFoundError

    monkeypatch.setattr(dense_batches, "_scatter", unavailable)
    assert dense_batches.encode_batches(pa.chunked_array([["ab"]]), encoder, 1, 2) is None


def test_invalid_prefix_cannot_reach_native_copy():
    pytest.importorskip("gigatoken")

    class InvalidEncoder:
        def encode_batch_padded(self, *args, **kwargs):
            return np.zeros((1, 1), np.uint32), np.array([2], dtype=np.int64)

    with pytest.raises(ValueError, match="length"):
        dense_batches.encode_batches(pa.chunked_array([["abc"]]), InvalidEncoder(), None, 2)


def test_parallel_packing_keeps_ties_and_chunk_boundaries():
    rows = Dataset.from_dict({"input_ids": [[i] * (1 + i % 70) for i in range(3200)]}).select(range(33, 3151))
    config = SimpleNamespace(mode="text", max_length=37, packing_strategy="bfd", num_proc=4)
    assert pack_in_memory(rows, config)[:] == pack_dataset(rows, seq_length=37, strategy="bfd")[:]


def test_native_plan_preserves_fifo_and_partial_blocks():
    dense_batches._scatter()
    # Two equal bins take one fragment each, before the next pair of fragments.
    lengths = np.array([7, 7, 2, 2, 1, 1, 0], dtype=np.int32)
    order = np.arange(len(lengths), dtype=np.int64)
    indices, bounds = dense_batches.plan_bins(lengths, order, 10)
    assert indices.tolist() == [0, 2, 4, 1, 3, 5]
    assert bounds.tolist() == [0, 3, 6]
    order[2] = len(order)
    with pytest.raises(ValueError, match="document"):
        dense_batches.plan_bins(lengths, order, 10)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
