# SPDX-License-Identifier: Apache-2.0
"""Prepare the fixed SemEval SFT, development and test files."""

import argparse
import hashlib
import json
import re
import unicodedata
from collections import defaultdict
from pathlib import Path

SOURCE_PATHS = {
    "train": ("train_data/subtask 1/train_data.json", "d6d6fad0bf58dbd6ba824fa4db91fe8726493d0587a6ed474479141df2a90719"),
    "test": ("test_data/subtask 1/test_data_subtask_1.json", "9ba98e2ebb473b34c627db355f715c890f54e63c3e825b04a85a8879a316ad56"),
}
SYSTEM = (
    "Judge whether the conclusion of the categorical syllogism follows logically from its premises. "
    "Treat the premises as true and judge logical validity independently of whether the statements "
    "sound plausible in the real world. Reply with 1 if valid or 0 if invalid. Output only the digit."
)
CONTEXT_LENGTH = 256
BATCH_SIZE = 8
DEV_SIZE = 160


def sha(data):
    return hashlib.sha256(data).hexdigest()


def canonical(text):
    return " ".join(re.findall(r"\w+", unicodedata.normalize("NFKC", text).casefold()))


def split_key(row):
    return hashlib.sha256(f"qwen4-logic-proof-20261206:{row['id']}".encode()).digest()


def split(source):
    rows = {}
    for split_name, (filename, expected_digest) in SOURCE_PATHS.items():
        content = (source / filename).read_bytes()
        if sha(content) != expected_digest:
            raise ValueError(f"Unexpected revision for {filename}")
        rows[split_name] = json.loads(content)
    test_text = {canonical(row["syllogism"]) for row in rows["test"]}
    clean = [row for row in rows["train"] if canonical(row["syllogism"]) not in test_text]
    if len(clean) != 958:
        raise ValueError("Unexpected overlap with the official test")
    groups = defaultdict(list)
    for row in clean:
        groups[row["validity"], row["plausibility"]].append(row)
    counts = {group: len(bucket) * DEV_SIZE // len(clean) for group, bucket in groups.items()}
    remainder = DEV_SIZE - sum(counts.values())
    order = sorted(groups, key=lambda group: (-(len(groups[group]) * DEV_SIZE % len(clean)), group))
    for group in order[:remainder]:
        counts[group] += 1
    train, dev = [], []
    for group, items in sorted(groups.items()):
        ordered = sorted(items, key=split_key)
        train.extend(ordered[counts[group]:])
        dev.extend(ordered[:counts[group]])
    return {"train": sorted(train, key=split_key), "dev": sorted(dev, key=split_key), "test": rows["test"]}


def messages(row):
    return [
        {"role": "system", "content": SYSTEM},
        {"role": "user", "content": row["syllogism"].strip()},
    ]


def render(model, splits):
    from transformers import AutoTokenizer
    from transformers.dynamic_module_utils import get_class_from_dynamic_module

    tokenizer = AutoTokenizer.from_pretrained(
        model, trust_remote_code=True, local_files_only=True, use_fast=False
    )
    encoder = get_class_from_dynamic_module(
        "encoding_qwen4.Qwen4ChatEncoder", str(model), local_files_only=True
    )(tokenizer)
    samples = []
    for row in splits["train"]:
        completion = {"role": "assistant", "content": str(int(row["validity"]))}
        ids, labels = encoder.render_tokens_and_labels(
            [*messages(row), completion], reasoning_effort="off"
        )
        if len(ids) <= CONTEXT_LENGTH:
            samples.append({"id": str(row["id"]), "input_ids": ids, "labels": labels})
    usable = len(samples) // BATCH_SIZE * BATCH_SIZE
    if usable != 792:
        raise ValueError("Tokenizer or input differs from the validated 792-row recipe")
    output = {"train": samples[:usable]}
    for split_name in ("dev", "test"):
        output[split_name] = [
            {
                "id": index,
                "case_id": str(row["id"]),
                "gold_answer": str(int(row["validity"])),
                "plausible": row["plausibility"],
                "prompt_ids": encoder.render_tokens(
                    messages(row), reasoning_effort="off", add_generation_prompt=True
                ),
            }
            for index, row in enumerate(splits[split_name])
        ]
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--semeval", required=True, type=Path)
    parser.add_argument("--model", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    rows = render(args.model, split(args.semeval))
    args.output.mkdir(parents=True, exist_ok=False)
    checksums = {}
    for name, examples in rows.items():
        data = "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in examples).encode()
        filename = f"logic-{name}.jsonl"
        (args.output / filename).write_bytes(data)
        checksums[filename] = sha(data)
    receipt = {"counts": {name: len(data) for name, data in rows.items()}, "sha256": checksums}
    (args.output / "receipt.json").write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
