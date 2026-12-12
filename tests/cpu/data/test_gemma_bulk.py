"""Check the direct loader, document boundaries and order on a real local Gemma tokenizer."""

import os

import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from datasets import Dataset
from transformers import AutoTokenizer

from halo.data.preprocessed.gemma_bulk import load_local_gemma, local_strings, map_bulk
from halo.data.preprocessed.metadata import PreprocessingConfig
from halo.data.preprocessed.packed_text import _finish_ids


@pytest.fixture(scope="module")
def gemma():
    path = os.environ.get("GEMMA_TEST_TOKENIZER")
    if not path:
        pytest.skip("Set GEMMA_TEST_TOKENIZER to a local Gemma 4 tokenizer to run the integration checks")
    config = PreprocessingConfig(model_name_or_path=path, mode="text", pack_sequences=True, max_length=32, num_proc=2)
    oracle = AutoTokenizer.from_pretrained(path, local_files_only=True)
    tok = load_local_gemma(config)
    assert tok is not None and len(tok) == len(oracle) == 262144
    assert tok.backend_tokenizer.to_str() == oracle.backend_tokenizer.to_str()
    assert tok.all_special_ids == oracle.all_special_ids
    return config, oracle, tok


@pytest.mark.parametrize("masks,eos", [(True, True), (False, False)])
def test_bulk_edge_cases(gemma, monkeypatch, masks, eos):
    config, hf, fast = gemma
    monkeypatch.setenv("TOKENIZERS_PARALLELISM", "false")
    monkeypatch.setattr(config, "append_eos", eos)
    strings = [
        None,
        "",
        " ",
        "\n\n\t\x00",
        "① ▂▁S  t\r\nབོད་",
        " 👋🏽",
        "a" * 4097,
        "a\u0301á",
        "x".join(hf.all_special_tokens),
        "\U0010ffff\U00010001",
        "A\u00a0B ",
        *hf.all_special_tokens,
    ]
    data = Dataset(pa.table({"text": pa.array(strings, type=pa.large_string())}))
    got = map_bulk(data, fast, config, masks, 2, _finish_ids)
    assert got is not None
    expected = []
    for doc in strings:
        if doc:
            ids = hf(doc, add_special_tokens=False, truncation=False)["input_ids"]
            if eos:
                ids.append(hf.eos_token_id)
            if ids:
                row = {"input_ids": ids}
                if masks:
                    row["attention_mask"] = [1] * len(ids)
                expected.append(row)
    assert list(got) == expected


def test_indices_preserved_by_fallback(gemma):
    cfg, _, tok = gemma
    data = Dataset.from_dict({"text": ["x", "y"]}).select([1, 0])
    assert map_bulk(data, tok, cfg, True, 2, _finish_ids) is None


def test_local_strings_fingerprint(tmp_path):
    p = tmp_path / "a.parquet"
    pq.write_table(pa.table({"text": ["a", "b", None]}), p)
    first = local_strings(p)
    assert list(first["text"]) == ["a", "b", None]
    pq.write_table(pa.table({"text": ["a", "c", None]}), p)
    assert local_strings(p)._fingerprint != first._fingerprint
    pq.write_table(pa.table({"number": [0]}), p)
    assert local_strings(p) is None


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
