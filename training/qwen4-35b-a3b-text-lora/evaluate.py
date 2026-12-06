# SPDX-License-Identifier: Apache-2.0
"""Score fixed SemEval prompts with two vLLM completions endpoints."""

import argparse
import concurrent.futures
import json
import re
import unicodedata
import urllib.request
from pathlib import Path

OPTIONS = {"temperature": 0, "top_p": 1, "max_tokens": 8, "seed": 42}


BOX = re.compile(r"\\(?:boxed|fbox)\s*{")
INTEGER = re.compile(r"[+-]?(?:[0-9]+|[0-9]{1,3}(?:,[0-9]{3})+)")
FINAL = re.compile(r"(?i)(?:final\s+answer|answer)\s*[:=]\s*(.*)$")


def answer(text):
    for start in reversed(list(BOX.finditer(text))):
        depth = 1
        for right in range(start.end(), len(text)):
            token = text[right]
            depth += (token == "{") - (token == "}")
            if not depth:
                return parse_integer(text[start.end():right])
    last_line = next((s.strip() for s in reversed(text.splitlines()) if s.strip()), "")
    prefixed = FINAL.match(last_line)
    return parse_integer(prefixed[1] if prefixed else last_line)


def parse_integer(text):
    text = unicodedata.normalize("NFKC", text).strip().replace("−", "-").replace(r"\,", ",")
    text = text.strip("$").removesuffix(".").strip().strip("*").strip("$").strip()
    if len(text) < 64 and INTEGER.fullmatch(text):
        return int(text.replace(",", ""))
    return None


def predict(endpoint, model, row):
    body = {"model": model, "prompt": row["prompt_ids"], **OPTIONS}
    request = urllib.request.Request(
        endpoint.rstrip("/") + "/v1/completions",
        data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(request, timeout=120) as response:
        choice, = json.load(response)["choices"]
    return {"text": choice["text"], "parsed_answer": answer(choice["text"])}


def evaluate(endpoint, model, rows):
    with concurrent.futures.ThreadPoolExecutor(max_workers=12) as executor:
        return list(executor.map(lambda row: predict(endpoint, model, row), rows))


def score(rows, baseline, adapter):
    paired = []
    gains = regressions = old_correct = new_correct = 0
    for row, old_result, new_result in zip(rows, baseline, adapter, strict=True):
        gold = int(row["gold_answer"])
        old = old_result["parsed_answer"] == gold
        new = new_result["parsed_answer"] == gold
        old_correct += old
        new_correct += new
        gains += new and not old
        regressions += old and not new
        paired.append({"id": row["case_id"], "gold": gold, "base": old_result, "lora": new_result})
    return {
        "n": len(rows),
        "base_correct": old_correct,
        "lora_correct": new_correct,
        "wrong_to_right": gains,
        "right_to_wrong": regressions,
        "delta_pp": 100 * (gains - regressions) / len(rows),
        "paired": paired,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", required=True, type=Path)
    parser.add_argument("--baseline", required=True)
    parser.add_argument("--adapter", required=True)
    parser.add_argument("--model", default="qwen4-text-lora")
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    rows = [json.loads(line) for line in args.data.read_text(encoding="utf-8").splitlines()]
    if len(rows) not in (160, 191) or len({row["case_id"] for row in rows}) != len(rows):
        raise ValueError("Expected the complete frozen SemEval development or test split")
    if args.baseline.rstrip("/") == args.adapter.rstrip("/"):
        raise ValueError("Baseline and adapter must use separate serving endpoints")
    baseline = evaluate(args.baseline, args.model, rows)
    adapter = evaluate(args.adapter, args.model, rows)
    result = score(rows, baseline, adapter)
    with args.output.open("x", encoding="utf-8") as stream:
        json.dump(result, stream, indent=2, ensure_ascii=False)
        stream.write("\n")
    print(json.dumps({key: val for key, val in result.items() if key != "paired"}))


if __name__ == "__main__":
    main()
