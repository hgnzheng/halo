"""Pluggable text→ids backend for dataset tokenization: ``hf`` (default), or ``gigatoken`` (optional extra), a proxy
encoding through gigatoken's Rust encoder after verifying on a probe set that both produce identical ids."""

from __future__ import annotations

import hashlib
import logging
from importlib.metadata import version
from typing import TYPE_CHECKING, Any, Literal, get_args

if TYPE_CHECKING:
    from transformers import PreTrainedTokenizer

try:
    import gigatoken
except ImportError:
    gigatoken = None

logger = logging.getLogger(__name__)

TokenizerBackend = Literal["hf", "gigatoken"]
TOKENIZER_BACKENDS: tuple[str, ...] = get_args(TokenizerBackend)

_PROBE_TEXTS = (
    "The quick brown fox jumps over the lazy dog. 12345",
    "Ünïcodé — em—dashes… “quotes” and emoji 🚀🔥",
    "def f(x):\n\treturn x * 2  # comment\n\n\n   trailing   spaces   ",
)
# Cap the special-token join probe (a tokenizer can declare hundreds of specials).
_MAX_SPECIAL_TOKEN_PROBES = 8
# Shorter than every probe, so the comparison truncates; production paths encode with truncation=True.
_TRUNCATION_PROBE_LENGTH = 4


def _rebuild_proxy(tokenizer: Any) -> GigatokenTokenizerProxy:
    """Unpickle hook: recreate the proxy with the Rust backend dropped (rebuilt lazily)."""
    proxy = GigatokenTokenizerProxy.__new__(GigatokenTokenizerProxy)
    object.__setattr__(proxy, "_wrapped", tokenizer)
    object.__setattr__(proxy, "_compat", None)
    return proxy


class GigatokenTokenizerProxy:
    """Stand-in for an HF tokenizer encoding via gigatoken. Only ``__call__`` reaches Rust; ``__class__`` reports the
    wrapped type so ``isinstance`` checks behave. The backend is dropped on pickling and rebuilt lazily in map
    workers."""

    def __init__(self, tokenizer: PreTrainedTokenizer) -> None:
        if gigatoken is None:
            raise ImportError(
                "tokenizer_backend='gigatoken' requires the gigatoken package. "
                "Install the extra: uv pip install 'halo[gigatoken]'."
            )
        object.__setattr__(self, "_wrapped", tokenizer)
        object.__setattr__(self, "_compat", gigatoken.Tokenizer(tokenizer).as_hf())

    def __call__(self, text: Any = None, **kwargs: Any) -> Any:
        if self._compat is None:
            object.__setattr__(self, "_compat", gigatoken.Tokenizer(self._wrapped).as_hf())
        return self._compat(text, **kwargs)

    @property  # type: ignore[misc]
    def __class__(self) -> type:
        return type(self._wrapped)

    def __getattr__(self, name: str) -> Any:
        if name in ("_wrapped", "_compat"):
            raise AttributeError(name)
        return getattr(self._wrapped, name)

    def __setattr__(self, name: str, value: Any) -> None:
        if name in ("_wrapped", "_compat"):
            object.__setattr__(self, name, value)
        else:
            setattr(self._wrapped, name, value)

    def __len__(self) -> int:
        return len(self._wrapped)

    def __reduce__(self):
        return (_rebuild_proxy, (self._wrapped,))


def _equivalence_probes(tokenizer: PreTrainedTokenizer) -> list[str]:
    probes = list(_PROBE_TEXTS)
    special_tokens = [tok for tok in tokenizer.all_special_tokens if isinstance(tok, str)]
    if special_tokens:
        probes.append(" text between ".join(special_tokens[:_MAX_SPECIAL_TOKEN_PROBES]))
    if getattr(tokenizer, "chat_template", None):
        try:
            probes.append(
                tokenizer.apply_chat_template(
                    [
                        {"role": "user", "content": "backend probe?"},
                        {"role": "assistant", "content": "backend probe."},
                    ],
                    tokenize=False,
                )
            )
        except Exception as exc:  # a template needing extra kwargs is not a backend defect
            logger.debug("Skipping chat-template equivalence probe (render failed: %s)", exc)
    return probes


def _verify_backend_equivalence(tokenizer: PreTrainedTokenizer, proxy: GigatokenTokenizerProxy) -> None:
    """Raise if the proxy and the HF tokenizer disagree on any probe's token IDs, untruncated or truncated."""
    for text in _equivalence_probes(tokenizer):
        for add_special_tokens in (False, True):
            for extra in ({}, {"truncation": True, "max_length": _TRUNCATION_PROBE_LENGTH}):
                expected = tokenizer(text, add_special_tokens=add_special_tokens, **extra)["input_ids"]
                actual = list(proxy(text, add_special_tokens=add_special_tokens, **extra)["input_ids"])
                if expected != actual:
                    raise ValueError(
                        f"gigatoken backend diverges from the HF tokenizer "
                        f"({tokenizer.name_or_path}) on probe {text[:60]!r} "
                        f"(add_special_tokens={add_special_tokens}, {extra or 'untruncated'}): "
                        f"{expected[:10]}... != {actual[:10]}... "
                        f"This tokenizer is not gigatoken-compatible; use tokenizer_backend='hf'."
                    )


def resolve_tokenizer_backend(tokenizer: PreTrainedTokenizer, backend: str) -> PreTrainedTokenizer:
    """Return the tokenizer to encode with under ``backend`` ("hf" passes through)."""
    if backend == "hf":
        return tokenizer
    if backend != "gigatoken":
        raise ValueError(f"Unknown tokenizer_backend {backend!r}; expected one of {TOKENIZER_BACKENDS}.")
    # type(), not isinstance(): the proxy spoofs __class__ to the wrapped type.
    if type(tokenizer) is GigatokenTokenizerProxy:
        return tokenizer
    proxy = GigatokenTokenizerProxy(tokenizer)
    _verify_backend_equivalence(tokenizer, proxy)
    logger.info("Tokenizing with the gigatoken backend (IDs verified against %s).", tokenizer.name_or_path)
    return proxy


def install_processor_backend(processor: Any, backend: str) -> Any:
    """Install the ``backend`` tokenizer as ``processor.tokenizer`` on a VLM processor, which tokenizes internally."""
    if backend == "hf":
        return processor
    tokenizer = getattr(processor, "tokenizer", None)
    if tokenizer is None:
        raise ValueError(f"tokenizer_backend={backend!r} requires a processor with a .tokenizer attribute.")
    processor.tokenizer = resolve_tokenizer_backend(tokenizer, backend)
    return processor


def supports_bulk_text(tokenizer: PreTrainedTokenizer) -> bool:
    """Only standard fast tokenizers with deterministic, unpadded BPE can bypass Python encoding."""
    from tokenizers.models import BPE  # noqa: PLC0415
    from transformers import PreTrainedTokenizerFast  # noqa: PLC0415

    backend = getattr(tokenizer, "backend_tokenizer", None)
    return (
        type(tokenizer).__module__.startswith("transformers.")
        and isinstance(tokenizer, PreTrainedTokenizerFast)
        and isinstance(getattr(backend, "model", None), BPE)
        and not backend.model.dropout
        and not backend.padding
        and not backend.truncation
        and not backend.encode_special_tokens
        and not tokenizer.split_special_tokens
        and all(
            name not in vars(tokenizer)
            and getattr(type(tokenizer), name, None) is getattr(PreTrainedTokenizerFast, name, None)
            for name in ("__call__", "_call_one", "_encode_plus", "_batch_encode_plus", "_convert_encoding")
        )
    )


# Serialized HF backends checked against the complete raw-text corpus.
# Never reuse the result across a tokenizer edit or native library upgrade.
_BULK_BPE_MODELS = frozenset(
    {
        "bca34862f49c6a63155300a313b0d3f901ad1c16d619d19c2677ba963449085d",  # gemma
        "7ca7bd18015536698dfdf8bc372502d1d9325071ecd18613b9dae533277d328e",  # meta
        "41e00eccf531cffc2e562d38bdd879d41e5044ea279af5b73c6a32aabcc8fe04",  # qwen
        "4d765ac5a92a75f240af39f9358a09a140216dce113e57754c91042ef8b9e4e8",  # qwen35
        "75ee1c960924a2b63bd7999344c715ebb58fbb596ccea66e7bb7a21844e5bd00",  # inkling
        "09cb931bc995f3c3241983c8f224d7a0ba02a985f529216f32ebc1866f8d6ae1",  # nemotron
        "5d166cf76a735006c818d9bbd4e4052ec03011c243969a1b6d6697685bc77b70",  # gpt
    }
)


def bulk_encoder(tokenizer: PreTrainedTokenizer):
    """Build from live state, then check the actual native API with all added token boundaries."""
    raw = tokenizer.backend_tokenizer.to_str()
    if (
        gigatoken is None
        or version("gigatoken") != "0.9.0"
        or version("tokenizers") != "0.23.1"
        or version("transformers") != "5.24.1"
        or hashlib.sha256(raw.encode()).hexdigest() not in _BULK_BPE_MODELS
    ):
        raise ValueError("No full-corpus parity check for this BPE backend")
    encoder = gigatoken.Tokenizer.from_json(raw)
    backend = tokenizer.backend_tokenizer
    probes = [*_PROBE_TEXTS, "", "  a  b\r\n\t▁", "漢字🙂\x00", "e\u0301  é  👋🏽\r\n"]
    probes.extend(f"a{t.content}b" for t in backend.get_added_tokens_decoder().values())
    expected = [e.ids for e in backend.encode_batch_fast(probes, add_special_tokens=False)]
    if backend.model.byte_fallback:
        actual = encoder.encode_batch(probes, parallel=False).to_list()
    else:
        source = gigatoken.BytesSource([text.encode() for text in probes])
        ids, lengths = encoder.encode_batch_padded(source, 0, parallel=False)
        actual = [row[:length].tolist() for row, length in zip(ids, lengths, strict=True)]
    if actual != expected:
        raise ValueError("Native BPE failed identity check")
    return encoder
