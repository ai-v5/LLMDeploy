# SPDX-License-Identifier: AGPL-3.0-only
"""Pair the prepared base and the dev-selected model on one frozen test packet."""

import argparse
import hashlib
import json
import math
import os
from pathlib import Path

import torch
import torch.distributed as dist

from prepare_mmlu import LETTERS, TOKENS_SHA256


PACKETS = {
    "semeval": (191, "077c7c36b9fb8b121213e2a4fe10c18e13974e11db93a6dcfb94224c894481f2"),
    "mmlu": (12032, TOKENS_SHA256),
}


def read_packet(path, name):
    data = path.read_bytes()
    n, digest = PACKETS[name]
    if hashlib.sha256(data).hexdigest() != digest:
        raise ValueError(f"Expected the frozen {name} input")
    rows = [json.loads(s) for s in data.splitlines()]
    if len(rows) != n:
        raise ValueError("Incomplete evaluation")
    return rows


def waves(rows, world, budget=2304):
    ordered = sorted(enumerate(rows), key=lambda pair: len(pair[1]["prompt_ids"]))
    start = 0
    while start < len(rows):
        end = start
        for _, row in ordered[start:start + 16 * world]:
            if math.ceil((end + 1 - start) / world) * len(row["prompt_ids"]) > budget:
                break
            end += 1
        if end == start:
            raise ValueError("A prompt exceeds the per-rank token budget")
        yield ordered[start:end]
        start = end


def mmlu(model, rows, decoder, device, rank, world):
    for wave in waves(rows, world):
        assigned = wave[rank::world]
        # Padding also keeps ranks with no real row in the same FSDP collectives.
        batch = assigned + [wave[-1]] * (math.ceil(len(wave) / world) - len(assigned))
        width = len(wave[-1][1]["prompt_ids"])
        prompts = [r["prompt_ids"] for _, r in batch]
        inputs = torch.tensor([s + [decoder.pad_token_id] * (width - len(s)) for s in prompts], device=device)
        last = torch.tensor([len(s) - 1 for s in prompts], device=device)
        mask = torch.arange(width, device=device)[None, :] <= last[:, None]
        logits = model(inputs, mask, (torch.arange(len(batch), device=device), last)).float()
        choices = [r["option_ids"] for _, r in batch]
        indices = torch.tensor([ids + [ids[0]] * (10 - len(ids)) for ids in choices], device=device)
        values = logits.gather(1, indices).tolist()
        for (i, row), scores in zip(assigned, values[:len(assigned)], strict=True):
            scores = scores[:len(row["option_ids"])]
            if not all(map(math.isfinite, scores)):
                raise ValueError("Nonfinite option score")
            yield i, LETTERS[scores.index(max(scores))]


@torch.no_grad()
def evaluate(task, model, rows, decoder, device, rank, world):
    from runtime import predict

    model.eval()
    if task == "mmlu":
        return dict(mmlu(model, rows, decoder, device, rank, world))
    results = predict(model, rows, decoder, device, rank, world, batch_size=3)
    return {i: reply["text"] for i, reply in results}


def paired(rows, task, base, trained):
    from evaluate import answer

    if base.keys() != trained.keys():
        raise ValueError("Both models must answer the same rows")
    for i in sorted(base):
        row = rows[i]
        if task == "semeval":
            key, gold = row["case_id"], int(row["gold_answer"])
            a, b = answer(base[i]), answer(trained[i])
        else:
            key, gold = row["id"], row["gold_answer"]
            a, b = base[i], trained[i]
        yield dict(i=i, id=key, category=row.get("category", "logic"), gold=gold,
                   base=base[i], trained=trained[i], before=a == gold, after=b == gold)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("weights", "checkpoint", "packet", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--task", choices=PACKETS, required=True)
    args = parser.parse_args()
    rank, world = int(os.environ["LOCAL_RANK"]), int(os.environ["WORLD_SIZE"])
    if world != 8 or not (args.checkpoint / "selected.json").is_file() or args.output.exists():
        parser.error("Use eight ranks, a selected MXFP8 run and a new output directory")
    import torch_npu  # noqa: F401

    from mxfp8_state import load_selected
    from runtime import Qwen4Decoder, make_model

    torch.npu.set_device(rank)
    device = torch.device("npu", rank)
    torch.manual_seed(139 + rank)
    dist.init_process_group("hccl")
    try:
        decoder = Qwen4Decoder(args.weights)
        model, ple = make_model(args.weights, "mxfp8", device, rank, world)
        rows = read_packet(args.packet, args.task)
        base = evaluate(args.task, model, rows, decoder, device, rank, world)
        selection = load_selected(model, ple, args.checkpoint, rank, world)
        trained = evaluate(args.task, model, rows, decoder, device, rank, world)
        args.output.mkdir(parents=True, exist_ok=True)
        counts = [0, 0, 0, 0, 0]
        with (args.output / f"rank{rank}.jsonl").open("x", encoding="utf-8") as stream:
            for row in paired(rows, args.task, base, trained):
                stream.write(json.dumps(row, ensure_ascii=False) + "\n")
                a, b = row["before"], row["after"]
                counts = [v + int(u) for v, u in zip(counts, (1, a, b, b and not a, a and not b), strict=True)]
        total = torch.tensor(counts, dtype=torch.int32, device=device)
        dist.all_reduce(total)
        n, before, after, gains, drops = total.tolist()
        if n != len(rows) or after - before != gains - drops:
            raise ValueError("Incomplete paired scoring")
        if rank == 0:
            report = dict(task=args.task, selection=selection, n=n, base_correct=before,
                          trained_correct=after, delta_pp=100 * (after - before) / n, gains=gains, drops=drops)
            with (args.output / "summary.json").open("x", encoding="utf-8") as stream:
                json.dump(report, stream, indent=2)
            print(json.dumps(report), flush=True)
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
