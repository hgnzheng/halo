"""CPU regression tests for local packed text, full-column parity and exact retry."""

import struct
from types import SimpleNamespace

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from datasets import Dataset
from tokenizers import Tokenizer, models, pre_tokenizers
from transformers import PreTrainedTokenizerFast
from trl.data_utils import pack_dataset

from halo.data.preprocessed import bulk_text, parquet_strings
from halo.data.preprocessed.packing import pack_in_memory
from halo.model_loading import tokenizer_backend


def _tokenizer():
    backend = Tokenizer(models.BPE({"a": 0, "b": 1, "<eos>": 2, "ab": 3}, [("a", "b")]))
    backend.pre_tokenizer = pre_tokenizers.Whitespace()
    return PreTrainedTokenizerFast(tokenizer_object=backend, eos_token="<eos>")


@pytest.mark.parametrize("eos", [None, 9])
def test_finish_preserves_sliced_offsets_and_empty_encodings(eos):
    values = pa.array([[5, 6], [1, 2], [], [4], [7]], type=pa.large_list(pa.uint32())).slice(1, 3)
    ids = bulk_text._finish(values, eos)
    assert ids.type == pa.list_(pa.int32())
    assert ids.to_pylist() == ([[1, 2], [4]] if eos is None else [[1, 2, 9], [9], [4, 9]])


def test_overflow_is_rejected():
    with pytest.raises(ValueError, match="int32"):
        bulk_text._finish(pa.array([[1 << 31]], type=pa.large_list(pa.uint32())), 2)


@pytest.mark.parametrize("threaded", [True, False])
@pytest.mark.parametrize("mask", [True, False])
def test_order_and_empty_chunks(threaded, mask):
    ak = pytest.importorskip("awkward")

    class Encoder:
        def encode_batch(self, docs, *, parallel):
            assert parallel != threaded
            values = [s.encode() for s in docs.to_list()]
            return ak.unflatten(
                np.frombuffer(b"".join(values), dtype="uint8").astype("uint32"), list(map(len, values))
            )

    texts = ["a", "e\u0301", "", None, "👋🏽", " ", "中文\x00"] * 500
    column = pa.chunked_array([pa.array(["sentinel", *texts]).slice(1), pa.array([None, ""], pa.string())])
    result = bulk_text._encode(column, Encoder(), 7, mask, 3, threaded)
    expected = [list(s.encode()) + [7] for s in texts if s]
    assert result.column("input_ids").to_pylist() == expected
    if mask:
        assert result.column("attention_mask").to_pylist() == [[1] * len(ids) for ids in expected]
    else:
        assert result.column_names == ["input_ids"]


@pytest.mark.parametrize("fault", ["last_id", "boundary", "exception", "unregistered"])
def test_full_comparison_retries_all_rows(monkeypatch, fault):
    tok = _tokenizer()
    cfg = SimpleNamespace(append_eos=True, text_field="text", num_proc=2)
    source = Dataset.from_dict({"text": ["ab", "a b", "", None, "a"]})
    expected = pa.chunked_array([[[3, 2], [0, 1, 2], [0, 2]]], type=pa.list_(pa.int32()))
    monkeypatch.setattr(bulk_text, "_eligible", lambda *_: True)
    if fault != "unregistered":
        monkeypatch.setattr(tokenizer_backend, "bulk_encoder", lambda *_: object())

    def faulty(*args):
        if fault == "exception":
            raise RuntimeError("batch failed")
        if fault == "unregistered":
            pytest.fail("Unknown backend was admitted")
        rows = [[3, 2], [0, 1, 2], [0, 1]] if fault == "last_id" else [[3, 2, 0], [1, 2], [0, 2]]
        return pa.table({"input_ids": pa.array(rows, pa.list_(pa.int32()))})

    monkeypatch.setattr(bulk_text, "_encode", faulty)
    result = bulk_text.encode_text(source, tok, cfg, "train", True, reference_ids=expected)
    assert result.data.column("input_ids").equals(expected)
    assert result.data.column("attention_mask").to_pylist() == [[1, 1], [1, 1, 1], [1, 1]]


def test_indexed_and_formatted_inputs_keep_the_map():
    cfg = SimpleNamespace(text_field="text")
    data = Dataset.from_dict({"text": ["a", "b"]})
    for view in [
        data.select([1, 0]),
        data.with_format("numpy"),
        data.add_column("labels", [1, 2]).with_format("arrow"),
    ]:
        assert bulk_text.encode_text(view, _tokenizer(), cfg, "train", True) is None


@pytest.mark.parametrize("dictionary", [True, False])
def test_flat_snappy_matches_every_arrow_value(tmp_path, dictionary):
    path = tmp_path / "text.parquet"
    values = [f"{i} " + "ab é😄\x00" * 320 for i in range(7501)]
    table = pa.table({"key": [str(i) for i in range(len(values))], "text": values})
    pq.write_table(table, path, compression="snappy", use_dictionary=dictionary)
    with pa.memory_map(str(path)) as source, pq.ParquetFile(source) as reader:
        got = parquet_strings.read_strings(reader, source, 2)
        assert got is not None
        assert got.equals(reader.read(), check_metadata=True)
    assert got.equals(table)


@pytest.mark.parametrize("change", ["null", "row_groups", "gzip", "version", "checksum"])
def test_unhandled_parquet_returns_control_to_arrow(tmp_path, change):
    path = tmp_path / "text.parquet"
    data = ["abcd" * 5000] * 1025
    if change == "null":
        data[-1] = None
    pq.write_table(
        pa.table({"text": data}),
        path,
        compression="gzip" if change == "gzip" else "snappy",
        use_dictionary=False,
        row_group_size=512 if change == "row_groups" else None,
        data_page_version="2.0" if change == "version" else "1.0",
        write_page_checksum=change == "checksum",
    )
    with pa.memory_map(str(path)) as source, pq.ParquetFile(source) as reader:
        assert parquet_strings.read_strings(reader, source, 2) is None
        assert reader.read().column(0).to_pylist() == data


def test_invalid_length_never_reaches_arrow_views():
    payload = struct.pack("<I", 2) + bytes([2, 1]) + struct.pack("<I", 32768) + b"x"
    with pytest.raises(ValueError, match="string length"):
        parquet_strings._decode((pa.Codec("snappy").compress(payload), len(payload), 1))


@pytest.mark.parametrize("limit", [1, 16, 64])
def test_packing_keeps_ties_and_batch_boundaries(limit):
    rows = Dataset.from_dict({"input_ids": [[i] * (i % 67 + 1) for i in range(2067)]}).select(range(11, 2051))
    config = SimpleNamespace(mode="text", max_length=limit, packing_strategy="bfd")
    got = pack_in_memory(rows, config)
    assert got[:] == pack_dataset(rows, seq_length=limit, strategy="bfd")[:]


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
