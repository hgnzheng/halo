"""The batched text bake must emit the row processor's exact surviving rows."""

import pickle
from multiprocessing import get_all_start_methods

import pyarrow as pa
import pytest
from datasets import Dataset
from tokenizers import Tokenizer, models, pre_tokenizers
from transformers import PreTrainedTokenizerFast

from halo.data.pipeline.coordinated_map import coordinated_pack
from halo.data.pipeline.rejected_rows import is_valid_example
from halo.data.pipeline.text_batch import build_text_batch_processor, supports_text_batch, text_batch_pool
from halo.data.pipeline.text_rows import build_text_row_processor
from halo.data.preprocessed.metadata import PreprocessingConfig
from halo.data.preprocessed.tokenization import tokenize_dataset


@pytest.mark.skipif("fork" not in get_all_start_methods(), reason="fork is unavailable")
@pytest.mark.parametrize("append_eos", [False, True])
@pytest.mark.parametrize("truncate", [False, True])
@pytest.mark.parametrize("max_length", [0, 1, 4, 5])
@pytest.mark.parametrize("eos_token", [None, "[EOS]"])
@pytest.mark.parametrize("split_special_tokens", [False, True])
def test_batch_matches_rows(append_eos, truncate, max_length, eos_token, split_special_tokens, monkeypatch):
    monkeypatch.setenv("TOKENIZERS_PARALLELISM", "false")
    backend = Tokenizer(models.WordLevel({"[UNK]": 0, "[EOS]": 1, "x": 2}, unk_token="[UNK]"))
    backend.pre_tokenizer = pre_tokenizers.Whitespace()
    tokenizer = PreTrainedTokenizerFast(tokenizer_object=backend, unk_token="[UNK]", eos_token=eos_token)
    tokenizer.split_special_tokens = split_special_tokens
    texts = ["", None, 42, False, " ", "x", "x " * 4, "x " * 5, "é 世界 🌍", "x [EOS] x"]
    row = build_text_row_processor(tokenizer, max_length, append_eos=append_eos, truncate=truncate)
    expected = [row({"text": text}) for text in texts]
    expected = [item for item in expected if is_valid_example(item)]
    batch = build_text_batch_processor(tokenizer, max_length, append_eos=append_eos, truncate=truncate, workers=3)
    tokenizer.backend_tokenizer.enable_padding(pad_id=0, pad_token="[UNK]")
    tokenizer.backend_tokenizer.enable_truncation(2)
    assert batch({"text": texts}).to_pylist() == expected
    with text_batch_pool(batch, 3) as map_batches:
        actual = batch({"text": texts}, map_batches=map_batches)
    assert actual.to_pylist() == expected
    assert actual.schema == pa.schema([("input_ids", pa.list_(pa.int32())), ("attention_mask", pa.list_(pa.int8()))])
    assert batch({}).num_rows == 0
    # An all-rejected first batch must not infer null columns or reorder later rows.
    source = Dataset.from_dict({"text": ["", None, "x", "x x"]})
    result = source.map(batch, batched=True, batch_size=2, remove_columns=source.column_names)
    assert result.to_list() == [item for text in source["text"] if is_valid_example(item := row({"text": text}))]


@pytest.mark.skipif("fork" not in get_all_start_methods(), reason="fork is unavailable")
def test_forked_worker_inherits_tokenizer(monkeypatch):
    monkeypatch.setenv("TOKENIZERS_PARALLELISM", "false")

    class UnpicklableTokenizer(PreTrainedTokenizerFast):
        def __getstate__(self):
            raise RuntimeError("tokenizer must be inherited")

    tokenizer = UnpicklableTokenizer(tokenizer_object=Tokenizer(models.WordLevel({"x": 0})))
    assert supports_text_batch(tokenizer)
    with pytest.raises(RuntimeError, match="must be inherited"):
        pickle.dumps(tokenizer)
    process = build_text_batch_processor(tokenizer, 16, append_eos=False, workers=2)
    expected = process({"text": ["x"] * 10})
    with text_batch_pool(process, 2) as map_batches:
        assert process({"text": ["x"] * 10}, map_batches=map_batches).equals(expected)


def test_custom_encoding_hooks_keep_row_path():
    class CustomTokenizer(PreTrainedTokenizerFast):
        def __call__(self, *args, **kwargs):
            return super().__call__(*args, **kwargs)

    tokenizer = CustomTokenizer(tokenizer_object=Tokenizer(models.WordLevel({"x": 0})))
    assert not supports_text_batch(tokenizer)
    assert not supports_text_batch(object())

    class CustomIds(PreTrainedTokenizerFast):
        def _convert_encoding(self, *args, **kwargs):
            data, encodings = super()._convert_encoding(*args, **kwargs)
            data["input_ids"] = [[0] for _ in encodings]
            return data, encodings

    assert not supports_text_batch(CustomIds(tokenizer_object=Tokenizer(models.WordLevel({"x": 0}))))


@pytest.mark.skipif("fork" not in get_all_start_methods(), reason="fork is unavailable")
def test_forked_bake_packs_logical_rows_in_order(tmp_path, monkeypatch):
    monkeypatch.setenv("HF_DATASETS_CACHE", str(tmp_path / "cache"))
    monkeypatch.setenv("TOKENIZERS_PARALLELISM", "false")
    backend = Tokenizer(models.WordLevel({"[UNK]": 0, "[EOS]": 1, "x": 2, "y": 3}, unk_token="[UNK]"))
    backend.pre_tokenizer = pre_tokenizers.Whitespace()
    tokenizer = PreTrainedTokenizerFast(tokenizer_object=backend, eos_token="[EOS]")
    config = PreprocessingConfig(
        model_name_or_path="unused", mode="text", max_length=16, pack_sequences=True, num_proc=3
    )
    texts = ["x " * (i % 19) + "y" if i % 7 else "" for i in range(5000)]
    source_dir = str(tmp_path / "source")
    Dataset.from_dict({"text": texts}).save_to_disk(source_dir)
    source = Dataset.load_from_disk(source_dir)
    row = build_text_row_processor(tokenizer, 16, truncate=False)

    for indices in (range(4500), range(4999, 199, -1)):
        view = source.select(indices)
        expected = Dataset.from_list([result for i in indices if is_valid_example(result := row({"text": texts[i]}))])
        actual = tokenize_dataset(view, tokenizer, config)
        assert actual.to_list() == expected.to_list()
        assert len(actual.cache_files) == 1
        packed = coordinated_pack(actual, 16, num_proc=1)
        reference = coordinated_pack(expected, 16, num_proc=1)
        assert packed.to_list() == reference.to_list()


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
