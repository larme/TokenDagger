#!/usr/bin/env python3
"""Convert DeepSeek tokenizer JSON to TokenDagger inputs and compare with HF."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, Iterable, List, Tuple

from transformers import AutoTokenizer
from transformers.convert_slow_tokenizer import bytes_to_unicode

import tokendagger


def _byte_decoder() -> Dict[str, int]:
    byte_encoder = bytes_to_unicode()
    return {v: k for k, v in byte_encoder.items()}


def _token_to_bytes(token: str, decoder: Dict[str, int]) -> bytes:
    out = bytearray()
    for ch in token:
        if ch in decoder:
            out.append(decoder[ch])
        else:
            out.extend(ch.encode("utf-8"))
    return bytes(out)


def load_deepseek_tokenizer(path: Path) -> Tuple[str, Dict[bytes, int], Dict[str, int]]:
    data = json.loads(path.read_text())

    if data.get("model", {}).get("type") != "BPE":
        raise ValueError("Expected BPE model in tokenizer JSON")

    pre = data.get("pre_tokenizer", {})
    if pre.get("type") != "Sequence":
        raise ValueError("Expected Sequence pre_tokenizer")

    split_patterns: List[str] = []
    for entry in pre.get("pretokenizers", []):
        if entry.get("type") == "Split":
            split_patterns.append(entry["pattern"]["Regex"])
    if not split_patterns:
        raise ValueError("No Split patterns found in pre_tokenizer")

    pat_str = "|".join(split_patterns)

    vocab = data["model"]["vocab"]
    decoder = _byte_decoder()
    mergeable_ranks: Dict[bytes, int] = {}
    for token, rank in vocab.items():
        mergeable_ranks[_token_to_bytes(token, decoder)] = int(rank)

    special_tokens: Dict[str, int] = {}
    for entry in data.get("added_tokens", []):
        if entry.get("special"):
            special_tokens[entry["content"]] = int(entry["id"])

    return pat_str, mergeable_ranks, special_tokens


def build_tokendagger(path: Path) -> tokendagger.Tokenizer:
    pat_str, mergeable_ranks, special_tokens = load_deepseek_tokenizer(path)
    return tokendagger.Encoding(
        name="deepseek",
        pat_str=pat_str,
        mergeable_ranks=mergeable_ranks,
        special_tokens=special_tokens,
    )


def compare_with_hf(
    hf_id: str,
    td_tokenizer: tokendagger.Tokenizer,
    texts: Iterable[str],
) -> int:
    hf = AutoTokenizer.from_pretrained(hf_id, use_fast=True)
    mismatches = 0
    for text in texts:
        hf_ids = hf.encode(text, add_special_tokens=False)
        td_ids = td_tokenizer.encode(text, allowed_special="all")
        if hf_ids != td_ids:
            mismatches += 1
            print("Mismatch:")
            print("text:", repr(text))
            print("hf  :", hf_ids[:40], "..." if len(hf_ids) > 40 else "")
            print("td  :", td_ids[:40], "..." if len(td_ids) > 40 else "")
    return mismatches


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--tokenizer-json", default="deepseek-tokenizer.json")
    parser.add_argument(
        "--hf-id",
        default="nvidia/DeepSeek-V3-0324-NVFP4",
        help="Hugging Face model ID to compare against",
    )
    args = parser.parse_args()

    tokenizer_path = Path(args.tokenizer_json)
    td_tokenizer = build_tokendagger(tokenizer_path)

    test_texts = [
        "Hello world!",
        "Numbers 1 12 123 1234 999",
        "中文测试，混合English 123。",
        "Whitespace\n\nNewlines\tand  spaces.",
        "Symbols: !@#$%^&*()_+-=[]{}|;':,./<>?",
        "<｜begin▁of▁sentence｜>Hello<｜end▁of▁sentence｜>",
        "Emoji 🤖🔥 and accented café résumé.",
        "A  multiline\nwith \t tabs and  double  spaces.",
    ]

    mismatches = compare_with_hf(args.hf_id, td_tokenizer, test_texts)
    if mismatches:
        raise SystemExit(f"Found {mismatches} mismatched encodings")
    print("All test texts match HF tokenizer output.")


if __name__ == "__main__":
    main()
