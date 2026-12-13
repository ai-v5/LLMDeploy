# SPDX-License-Identifier: AGPL-3.0-only
"""Run the fixed eight-device quantized SemEval full-SFT recipes."""

import argparse
import hashlib
import json
import os
import statistics
from pathlib import Path

import torch
import torch.distributed as dist
from torch.nn import functional as F

from export_checkpoint import export_rank
from runtime import REVISION, Qwen4Decoder, local_view, make_model, predict
from vq4 import ExpertAdamW, FrozenExperts, ProjectedExperts


PACKETS = {
    "train": (792, "8fa34d6c65993285eb59d5164cea64b2efdbcc5ca91a2b1cd4dd303f14ea72f4"),
    "dev": (160, "3a212cae9346255f4e9a6fc17de2118bebeacbe48507b3b093d2448bcda5c757"),
}
VQ4_PTQ_INDEX = "a37c8ddba70a8731e16422f024b554ae337ecb79b888d6055495619d3694394a"
STEPS = {"mxfp8": 99, "mxfp4": 99, "vq4": 64}
DEV_CHECKS = {"mxfp8": (24, 48, 72, 99), "mxfp4": (24, 48, 72, 99), "vq4": (8, 12, 24, 48, 64)}
CONTEXT = 160
WARMUP = 8


def load_packet(root, split):
    rows, expected = PACKETS[split]
    data = (root / f"logic-{split}.jsonl").read_bytes()
    if hashlib.sha256(data).hexdigest() != expected:
        raise ValueError(f"Unexpected SemEval {split} packet")
    values = [json.loads(line) for line in data.splitlines()]
    if len(values) != rows:
        raise ValueError(f"Unexpected SemEval {split} size")
    return values


def snapshot(named, rank, world):
    return {name: local_view(param, rank, world)[0].detach().to(device="cpu", copy=True)
            for name, param in named.items()}


@torch.no_grad()
def restore(named, saved, rank, world):
    for name, param in named.items():
        destination, _ = local_view(param, rank, world)
        destination.copy_(saved[name])


def development(model, rows, tokenizer, device, rank, world):
    predictions = predict(model, rows, tokenizer, device, rank, world, batch_size=3 if model.mx8 else 4)
    correct = sum(reply["parsed_answer"] == int(rows[index]["gold_answer"]) for index, reply in predictions)
    total = torch.tensor(correct, dtype=torch.int32, device=device)
    dist.all_reduce(total)
    return total.item()


def update(model, ple, optimizers, expert, row, device, pad, world):
    model.train()
    if model.mx8:
        model.mx8.calls.clear()
    for optimizer in optimizers:
        optimizer.zero_grad(set_to_none=True)
    n = len(row["input_ids"])
    if n > CONTEXT:
        raise ValueError("The training prompt does not fit the fixed context")
    ids = torch.tensor([row["input_ids"] + [pad] * (CONTEXT - n)], device=device)
    labels = torch.tensor([row["labels"][1:] + [-100] * (CONTEXT - n + 1)], device=device)
    mask = torch.arange(CONTEXT, device=device)[None, :] < n
    valid = labels.ne(-100)
    loss = F.cross_entropy(model(ids, mask, valid).float(), labels[valid])
    if not loss.isfinite().item():
        raise ValueError("Nonfinite SFT loss")
    loss.backward()
    if model.mx8:
        from mxfp8_state import check_update

        check_update(model, device)
    if ple.weight.grad is None:
        raise ValueError("Missing PLE gradient in full-parameter SFT")
    ple.weight.grad.div_(world)
    if expert is not None:
        expert.take_gradients()
    for optimizer in optimizers:
        optimizer.step()
    if expert is not None:
        expert.project()
    observed = loss.detach()
    dist.all_reduce(observed)
    return observed.item() / world


def run(args, device, rank, world):
    training = load_packet(args.data, "train")
    dev = load_packet(args.data, "dev")
    source = None
    if args.mode == "vq4":
        source = FrozenExperts(args.experts, verify=rank == 0)
        if source.digest != VQ4_PTQ_INDEX:
            raise ValueError("The recipe requires the published, untuned VQ4 baseline")
        dist.barrier()
    decoder = Qwen4Decoder(args.weights)
    model, ple = make_model(args.weights, "bf16" if source else args.mode, device, rank, world, source)
    if not all(param.requires_grad for param in model.parameters()):
        raise ValueError("The recipe updates the full model")
    args.lr, args.expert_lr, args.kl = 3e-6, 2e-4 if source else None, 0.0
    expert = ProjectedExperts(model, source, rank, world) if source else None
    if expert is not None:
        expert.fast_device = device
    named = {name: param for name, param in model.named_parameters()
             if expert is None or id(param) not in expert.device_parameter_ids}
    params = [param for param in named.values() if param is not ple.weight]
    if model.mx8:
        from mxfp8_state import HostAdamW, save_candidate

        model.mx8.bf16_backward = args.bf16_backward
        model.mx8.ordered_input_grad = args.ordered_input_grad
        optimizer = HostAdamW(params, args.lr)
    else:
        optimizer = torch.optim.AdamW(params, lr=args.lr, foreach=False, fused=False)
    ple_optimizer = torch.optim.AdamW([ple.weight], lr=args.lr, foreach=False, fused=False)
    optimizers = (ple_optimizer, optimizer) if model.mx8 else (optimizer, ple_optimizer)
    peaks = (args.lr, args.lr)
    if expert is not None:
        optimizers += (ExpertAdamW(expert, args.expert_lr, 2e-5),)
        peaks += (args.expert_lr,)
    before = development(model, dev, decoder, device, rank, world)
    curve = []
    best_correct, best_step = (before if model.mx8 else -1), 0
    best_weights, best_codes = {}, None
    for step in range(1, STEPS[args.mode] + 1):
        for opt, peak in zip(optimizers, peaks, strict=True):
            opt.param_groups[0]["lr"] = peak * min(step / WARMUP, 1.0)
        row = training[(step - 1) * world + rank]
        loss = update(model, ple, optimizers, expert, row, device, decoder.pad_token_id, world)
        for opt in optimizers:
            opt.zero_grad(set_to_none=True)
        if rank == 0:
            record = {"step": step, "loss": loss}
            if model.mx8:
                record.update(lr=optimizer.param_groups[0]["lr"], rank0_mxfp8_calls=dict(model.mx8.calls))
                curve.append(record)
            print(json.dumps(record), flush=True)
        if step in DEV_CHECKS[args.mode]:
            correct = development(model, dev, decoder, device, rank, world)
            if rank == 0:
                print(json.dumps({"step": step, "dev_correct": correct, "dev_questions": len(dev)}), flush=True)
            if correct > best_correct:
                best_correct, best_step = correct, step
                if model.mx8:
                    save_candidate(model, ple, args.export / f"step-{step:03d}", rank)
                    continue
                best_weights.clear()
                best_weights = snapshot(named, rank, world)
                if expert is not None:
                    best_codes = {key: dict(values) for key, values in expert.payloads.items()}
    if model.mx8 and rank == 0:
        # Retain the loss control even when no checkpoint improved on the base.
        args.export.mkdir(parents=True, exist_ok=True)
        losses = [row["loss"] for row in curve]
        receipt = dict(revision=REVISION, world=world, train_sha256=PACKETS["train"][1],
                       bf16_backward=args.bf16_backward, ordered_input_grad=args.ordered_input_grad)
        with (args.export / "training.json").open("x", encoding="utf-8") as stream:
            json.dump(dict(receipt, mean_loss=statistics.mean(losses),
                           last10_loss=statistics.mean(losses[-10:]), steps=curve), stream, indent=2)
    if best_correct <= before:
        raise ValueError("The selected checkpoint did not improve development accuracy")
    if model.mx8:
        if rank == 0:
            with (args.export / "selected.json").open("x", encoding="utf-8") as stream:
                json.dump(dict(receipt, step=best_step, dev_base=before, dev_correct=best_correct), stream, indent=2)
        dist.barrier()
        return
    restore(named, best_weights, rank, world)
    if expert is not None:
        expert.payloads = best_codes
    args.steps = best_step
    export_rank(args, model, ple, expert, rank, world)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=STEPS, required=True)
    for path in ("weights", "data", "export"):
        parser.add_argument("--" + path, type=Path, required=True)
    parser.add_argument("--experts", type=Path)
    parser.add_argument("--bf16-backward", action="store_true", help="MXFP8 forward with BF16 dX and dW")
    parser.add_argument("--ordered-input-grad", action="store_true", help="Sum top-k gradients in FP32 in a fixed order")
    args = parser.parse_args()
    if args.mode != "mxfp8" and (args.bf16_backward or args.ordered_input_grad):
        parser.error("The backward controls require --mode mxfp8")
    if (args.experts is not None) != (args.mode == "vq4") or args.export.exists():
        parser.error("VQ4 requires --experts. Export must be a new directory.")
    rank, world = int(os.environ["LOCAL_RANK"]), int(os.environ["WORLD_SIZE"])
    if world != 8:
        parser.error("This recipe requires one process per device on eight devices")
    import torch_npu  # noqa: F401

    torch.npu.set_device(rank)
    device = torch.device("npu", rank)
    torch.set_num_threads(8)
    torch.manual_seed(139 + rank)
    dist.init_process_group("hccl")
    try:
        run(args, device, rank, world)
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
