"""Franok-1 16,384-token BPE tokenizer builder and loader.

Builds the Franok-1 tokenizer from ``web/v2/tokenizer.json`` with:
- IDs 8, 9, 10 replaced by ``<think>``, ``</think>``, ``<|abstain|>``
- IDs 0..15 registered as special added_tokens
- Qwen2 pre-tokenizer regex (single-digit ``\\p{N}``, ByteLevel ``trim_offsets=False``,
  ``use_regex=False``) so llama.cpp matches ``tokenizer.ggml.pre = "qwen2"``
- HuggingFace ``tokenizer.json`` and ``tokenizer_config.json`` with chat template.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Union

from tokenizers import Tokenizer

SPECIAL_TOKENS: list[str] = [
    "<|pad|>",
    "<|bos|>",
    "<|end|>",
    "<|user|>",
    "<|assistant|>",
    "<|en|>",
    "<|tr|>",
    "<|system|>",
    "<think>",
    "</think>",
    "<|abstain|>",
    "<|reserved_11|>",
    "<|reserved_12|>",
    "<|reserved_13|>",
    "<|reserved_14|>",
    "<|reserved_15|>",
]

# Exact Qwen2 regex matched by llama.cpp LLAMA_VOCAB_PRE_TYPE_QWEN2.
QWEN2_PRETOKENIZER_REGEX: str = (
    r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}|"
    r" ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+"
)

CHAT_TEMPLATE: str = (
    "{{- '<|bos|>' -}}"
    "{%- for message in messages -%}"
    "{%- if message['role'] == 'system' -%}"
    "{{- '<|system|>' + message['content'] + '<|end|>' -}}"
    "{%- elif message['role'] == 'user' -%}"
    "{{- '<|user|>' + message['content'] + '<|end|>' -}}"
    "{%- elif message['role'] == 'assistant' -%}"
    "{{- '<|assistant|>' + message['content'] + '<|end|>' -}}"
    "{%- endif -%}"
    "{%- endfor -%}"
    "{%- if add_generation_prompt -%}"
    "{{- '<|assistant|>' -}}"
    "{%- endif -%}"
)

_DEFAULT_SOURCE_TOKENIZER: Path = (
    Path(__file__).resolve().parents[2] / "web" / "v2" / "tokenizer.json"
)


def build_tokenizer(
    out_dir: Union[str, Path],
    source_path: Union[str, Path, None] = None,
) -> Path:
    """Build Franok-1 tokenizer files in ``out_dir`` and return ``out_dir`` Path.

    Writes ``tokenizer.json`` and ``tokenizer_config.json`` suitable for both
    ``tokenizers.Tokenizer``, ``transformers.AutoTokenizer``, and ``llama.cpp``
    GGUF conversion with ``tokenizer.ggml.pre = "qwen2"``.
    """
    src = Path(source_path) if source_path is not None else _DEFAULT_SOURCE_TOKENIZER
    if not src.is_file():
        raise FileNotFoundError(f"Source tokenizer not found: {src}")

    with src.open("r", encoding="utf-8") as f:
        data = json.load(f)

    old_vocab: dict[str, int] = data["model"]["vocab"]
    if len(old_vocab) != 16384:
        raise ValueError(f"Expected 16384 vocab entries in {src}, got {len(old_vocab)}")

    # Rebuild vocab preserving exact ID order while replacing IDs 0..15.
    id_to_token: dict[int, str] = {idx: tok for tok, idx in old_vocab.items()}
    if len(id_to_token) != 16384:
        raise ValueError("Source tokenizer vocab has duplicate token IDs")

    replaced_old_tokens = {id_to_token[i] for i in (8, 9, 10)}
    for idx, tok in enumerate(SPECIAL_TOKENS):
        id_to_token[idx] = tok

    new_vocab: dict[str, int] = {id_to_token[i]: i for i in range(16384)}
    if len(new_vocab) != 16384:
        raise ValueError("Special token replacement introduced duplicate vocab strings")

    # Sanity-check that no merge references the replaced reserved tokens.
    merges = data["model"].get("merges", [])
    for merge in merges:
        parts = merge.split(" ") if isinstance(merge, str) else list(merge)
        if any(p in replaced_old_tokens for p in parts):
            raise ValueError(f"Unexpected merge referencing replaced reserved token: {merge}")

    data["model"]["vocab"] = new_vocab
    data["added_tokens"] = [
        {
            "id": idx,
            "content": tok,
            "single_word": False,
            "lstrip": False,
            "rstrip": False,
            "normalized": False,
            "special": True,
        }
        for idx, tok in enumerate(SPECIAL_TOKENS)
    ]
    data["normalizer"] = None
    data["pre_tokenizer"] = {
        "type": "Sequence",
        "pretokenizers": [
            {
                "type": "Split",
                "pattern": {"Regex": QWEN2_PRETOKENIZER_REGEX},
                "behavior": "Isolated",
                "invert": False,
            },
            {
                "type": "ByteLevel",
                "add_prefix_space": False,
                "trim_offsets": False,
                "use_regex": False,
            },
        ],
    }
    data["post_processor"] = None
    data["decoder"] = {
        "type": "ByteLevel",
        "add_prefix_space": False,
        "trim_offsets": False,
        "use_regex": False,
    }

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    tok_json_path = out / "tokenizer.json"
    with tok_json_path.open("w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)

    # Validate the generated tokenizer loads cleanly via Rust `tokenizers`.
    tok_obj = Tokenizer.from_file(str(tok_json_path))
    if tok_obj.get_vocab_size() != 16384:
        raise RuntimeError(f"Loaded tokenizer vocab size mismatch: {tok_obj.get_vocab_size()}")
    for idx, tok in enumerate(SPECIAL_TOKENS):
        if tok_obj.token_to_id(tok) != idx:
            raise RuntimeError(f"Special token {tok!r} mapped to {tok_obj.token_to_id(tok)}, expected {idx}")

    added_tokens_decoder = {
        str(idx): {
            "content": tok,
            "lstrip": False,
            "normalized": False,
            "rstrip": False,
            "single_word": False,
            "special": True,
        }
        for idx, tok in enumerate(SPECIAL_TOKENS)
    }
    tokenizer_config = {
        "tokenizer_class": "PreTrainedTokenizerFast",
        "model_max_length": 16384,
        "bos_token": "<|bos|>",
        "eos_token": "<|end|>",
        "pad_token": "<|pad|>",
        "unk_token": None,
        "add_bos_token": False,
        "add_eos_token": False,
        "add_prefix_space": False,
        "clean_up_tokenization_spaces": False,
        "added_tokens_decoder": added_tokens_decoder,
        "additional_special_tokens": SPECIAL_TOKENS[3:],
        "chat_template": CHAT_TEMPLATE,
    }
    with (out / "tokenizer_config.json").open("w", encoding="utf-8") as f:
        json.dump(tokenizer_config, f, ensure_ascii=False, indent=2)

    return out


def load_tokenizer(path: Union[str, Path]) -> Tokenizer:
    """Load a Franok-1 ``tokenizers.Tokenizer`` from a directory or ``tokenizer.json`` file."""
    p = Path(path)
    if p.is_dir():
        p = p / "tokenizer.json"
    if not p.is_file():
        raise FileNotFoundError(f"Tokenizer file not found: {p}")
    return Tokenizer.from_file(str(p))
