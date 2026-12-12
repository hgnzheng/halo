"""Check packed text paths with sliced Arrow buffers, missing rows and index indirection."""

from types import SimpleNamespace

import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from datasets import Dataset
from trl.data_utils import pack_dataset

from halo.data.pipeline import coordinated_map
from halo.data.preprocessed import packed_text, packing, preparation
from halo.data.preprocessed.packing import pack_in_memory
from halo.data.preprocessed.prepare_dataset_tool import _local_strings


@pytest.mark.parametrize("eos", [None, 42])
@pytest.mark.parametrize("include_mask", [True, False])
@pytest.mark.parametrize("threads", ["1", "2"])
def test_shared_encoder(monkeypatch, eos, include_mask, threads):
    class Encoder:
        def encode_batch(self, docs, *, parallel):
            assert parallel is (threads == "2")
            return [[ord(c) for c in row] for row in docs.to_list()]

    dataset = Dataset.from_dict({"text": ["omit", None, "abc", "", "界", "\n!"]}).select(range(1, 6))
    monkeypatch.setattr(packed_text, "_verified_encoder", lambda tokenizer: Encoder())
    monkeypatch.setattr(packed_text.backends, "gigatoken", object())
    monkeypatch.setattr(packed_text.os, "sched_getaffinity", lambda _: {0, 1})
    monkeypatch.setattr(packed_text, "is_multi_rank_run", lambda: False)
    monkeypatch.setenv("RAYON_NUM_THREADS", threads)
    config = SimpleNamespace(text_field="text", append_eos=eos is not None)
    args = SimpleNamespace(eos_token_id=eos), config, 2, include_mask
    output = packed_text._threaded_text(dataset, *args)
    expected = [[ord(c) for c in row] + ([] if eos is None else [eos]) for row in ("abc", "界", "\n!")]
    assert output["input_ids"][:] == expected
    if include_mask:
        assert output["attention_mask"][:] == [[1] * len(row) for row in expected]
    else:
        assert output.column_names == ["input_ids"]
    assert packed_text._threaded_text(dataset.select([3, 2, 1]), *args) is None
    monkeypatch.setattr(packed_text.os, "sched_getaffinity", lambda _: {0})
    assert packed_text._threaded_text(dataset, *args) is None


def test_bounded_parquet_reader(tmp_path):
    path = tmp_path / "corpus.parquet"
    table = pa.table({"text": ["a", "b", None]})
    pq.write_table(table, path)
    result = _local_strings(path)["train"]
    assert result["text"][:] == ["a", "b", None]
    pq.write_table(pa.table({"text": ["a", "c", None]}), path)
    assert _local_strings(path)["train"]._fingerprint != result._fingerprint
    pq.write_table(table.replace_schema_metadata({"source": "corpus"}), path)
    assert _local_strings(path) is None
    pq.write_table(pa.table({"text": [1, 2]}), path)
    assert _local_strings(path) is None


def test_eos_on_sliced_lists():
    ids = pa.array([[9, 8], [7], [], [6, 5]], type=pa.list_(pa.int32())).slice(1)
    output = packed_text._finish_ids(ids, 1, True).to_pydict()
    assert output == {"input_ids": [[7, 1], [1], [6, 5, 1]], "attention_mask": [[1, 1], [1], [1, 1, 1]]}


@pytest.mark.parametrize("length", [7, 31, 64])
def test_packed_batches_preserve_every_slot(length):
    # Ties, exact fits, long tails, two complete TRL batches and a partial one.
    docs = [[i] * (1 + i * 13 % 81) for i in range(2037)]
    rows = Dataset.from_dict({"input_ids": docs})
    config = SimpleNamespace(mode="text", max_length=length, packing_strategy="bfd")
    packed = pack_in_memory(rows, config)
    expected = pack_dataset(rows, seq_length=length, strategy="bfd")
    assert packed[:] == expected[:]
    assert pack_in_memory(rows.select([1, 5, 0]), config) is None
    assert pack_in_memory(rows.add_column("labels", docs), config) is None
    config.packing_strategy = "bfd_split"
    assert pack_in_memory(rows, config) is None


def test_wrong_special_token_falls_back(monkeypatch):
    class Encoder:
        def encode_batch(self, docs, *, parallel):
            return [[2] if "<end>" in x else [1] for x in docs]

    class Tokenizer:
        all_special_tokens = ["<end>"]
        name_or_path = "test"

        def __call__(self, text, **kwargs):
            return {"input_ids": [1]}

    monkeypatch.setattr(packed_text.backends, "gigatoken", SimpleNamespace(Tokenizer=lambda _: Encoder()))
    monkeypatch.setattr(packed_text, "is_multi_rank_run", lambda: False)
    monkeypatch.setattr(packed_text.os, "sched_getaffinity", lambda _: {0, 1})
    config = SimpleNamespace(text_field="text", append_eos=False)
    assert packed_text._threaded_text(Dataset.from_dict({"text": ["ok"]}), Tokenizer(), config, 2, True) is None


def test_bake_packs_in_memory_and_keeps_disk_fallback(monkeypatch, tmp_path):
    # Contiguous selection leaves an offset in the first Arrow chunk.
    lengths = [9, 6, 5, 5, 4, 4, 3, 2, 1]
    docs = [[i] * length for i, length in enumerate(lengths)]
    rows = Dataset.from_dict({"input_ids": docs}).select(range(1, len(docs)))
    expected = pack_dataset(rows, seq_length=8, strategy="bfd")[:]
    config = SimpleNamespace(mode="text", max_length=8, packing_strategy="bfd", pack_sequences=True, is_vlm=False)

    def tokenize(dataset, tokenizer, config, split, **kwargs):
        assert not kwargs["include_attention_mask"]
        return rows

    def no_worker_map(*args, **kwargs):
        pytest.fail("Packing in-memory token IDs sent the full table to worker processes")

    monkeypatch.setattr(preparation, "tokenize_dataset", tokenize)
    monkeypatch.setattr(preparation, "coordinated_pack", no_worker_map)
    got = preparation._tokenize_splits({"train": rows}, None, config, None)["train"]
    assert got[:] == expected
    assert not got.cache_files
    rows.save_to_disk(str(tmp_path / "ids"))
    assert pack_in_memory(Dataset.load_from_disk(str(tmp_path / "ids")), config) is None
    assert pack_in_memory(rows.with_format("numpy"), config) is None
    monkeypatch.setattr(packing, "is_multi_rank_run", lambda: True)
    assert pack_in_memory(rows, config) is None


def test_in_memory_pack_keeps_batch_boundaries(monkeypatch, tmp_path):
    def reject_pickle(*args, **kwargs):
        pytest.fail("in-memory input should not be serialized to each worker")

    monkeypatch.setenv("HF_DATASETS_CACHE", str(tmp_path))
    monkeypatch.setattr(coordinated_map, "_PickledOnceCallable", reject_pickle)
    monkeypatch.setattr(coordinated_map, "is_multi_rank_run", lambda: False)
    n = 2 * coordinated_map.PACK_BATCH_ROWS + 13
    docs = Dataset.from_dict({"input_ids": [[i] * (i % 37 + 1) for i in range(n)]})
    expected = pack_dataset(docs, 32, "bfd", map_kwargs={"keep_in_memory": True})
    actual = coordinated_map.coordinated_pack(docs, 32, num_proc=4)
    assert actual[:] == expected[:]
    assert actual.features == expected.features


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
