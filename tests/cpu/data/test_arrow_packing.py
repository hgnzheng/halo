"""Check packed text paths with sliced Arrow buffers, missing rows and index indirection."""

from types import SimpleNamespace

import pyarrow as pa
import pytest
from datasets import Dataset
from trl.data_utils import pack_dataset

from halo.data.preprocessed import packed_text, packing, preparation
from halo.data.preprocessed.packing import pack_in_memory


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


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
