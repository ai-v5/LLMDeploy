# SPDX-License-Identifier: AGPL-3.0-only
"""Rebuild the frozen zero-shot MMLU-Pro input from the pinned public test parquet."""

import argparse
import ast
import base64
import hashlib
import json
from pathlib import Path

PARQUET_SHA256 = "0e24a191921c2f453518a537a8b2117bd137e7714d4ef1565e9ba06c1ecb9ad8"
TOKENS_SHA256 = "2e9ece694e73771a78d153ca3f2e1d37332f5e83941971ed864f461931c5fc29"
LETTERS = "ABCDEFGHIJ"


def encoder(directory):
    import tiktoken

    # Read the pinned tokenizer's split expression without executing its Python module.
    tree = ast.parse((directory / "tokenization_qwen4.py").read_text(encoding="utf-8"))
    cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "Qwen4Tokenizer")
    pattern = next(ast.literal_eval(n.value) for n in cls.body if isinstance(n, ast.Assign)
                   and any(isinstance(t, ast.Name) and t.id == "pat_str" for t in n.targets))
    with (directory / "tiktoken.model").open("rb") as stream:
        ranks = {base64.b64decode(token): int(rank) for token, rank in map(bytes.split, stream)}
    return tiktoken.Encoding("qwen4", pat_str=pattern, mergeable_ranks=ranks, special_tokens={}).encode_ordinary


def prepare(source, model):
    import pyarrow.parquet as parquet

    if hashlib.sha256(source.read_bytes()).hexdigest() != PARQUET_SHA256:
        raise ValueError("Expected the pinned MMLU-Pro test split")
    encode = encoder(model)
    tokens = [encode(" " + c) for c in LETTERS]
    if any(len(t) != 1 for t in tokens) or len({t[0] for t in tokens}) != len(LETTERS):
        raise ValueError("Each option must have a distinct single-token continuation")
    output = bytearray()
    for row in parquet.read_table(source).to_pylist():
        options = [s for s in row["options"] if s != "N/A"]
        pos = row["answer_index"]
        if not 0 <= pos < len(options) <= len(LETTERS) or LETTERS[pos] != row["answer"]:
            raise ValueError("Unexpected MMLU-Pro answer")
        prompt = "Select the best answer to the following multiple-choice question. Respond with only its letter.\n\n"
        prompt += "Question: " + row["question"] + "\nOptions:\n"
        prompt += "".join(f"{letter}. {option}\n" for letter, option in zip(LETTERS, options))
        item = dict(id=row["question_id"], category=row["category"], gold_answer=row["answer"],
                    prompt_ids=encode(prompt + "Answer:"), option_ids=[t[0] for t in tokens[:len(options)]])
        output.extend((json.dumps(item, ensure_ascii=False, separators=(",", ":")) + "\n").encode())
    if hashlib.sha256(output).hexdigest() != TOKENS_SHA256:
        raise ValueError("Tokenized MMLU-Pro input differs from the frozen evaluation")
    return output


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("source", "model", "output"):
        parser.add_argument("--" + name, required=True, type=Path)
    args = parser.parse_args()
    packet = prepare(args.source, args.model)
    with args.output.open("xb") as f:
        f.write(packet)
