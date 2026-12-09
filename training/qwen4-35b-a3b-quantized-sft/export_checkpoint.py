# SPDX-License-Identifier: AGPL-3.0-only
"""Store FSDP2 output shards and assemble the trained checkpoint and VQ4 sidecars."""
import argparse
import json
import shutil
from collections import defaultdict
from contextlib import ExitStack
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist
from safetensors import safe_open
from safetensors.numpy import load_file as load_numpy
from safetensors.numpy import save_file as save_numpy
from safetensors.torch import save_file

from runtime import local_view
from vq4 import PROJECTION, FrozenExperts, REVISION, file_sha


INDEX = "model.safetensors.index.json"
RECEIPT = "qwen4_training_weights.json"
PLE_INTEGER_FIELDS = ("layer_multipliers", "ngram_heads_offsets", "ngram_heads_vocab_sizes")


def export_rank(args, model, ple, projected, rank, world):
    root = args.export
    root.mkdir(parents=True, exist_ok=True)
    rank_folder = root / f"rank{rank:02d}"
    rank_folder.mkdir()
    index = json.loads((args.weights / INDEX).read_bytes())
    groups = defaultdict(list)
    for key, filename in index["weight_map"].items():
        if projected is None or not PROJECTION.fullmatch(key):
            groups[filename].append(key)
    state = model.state_dict()
    shapes = {}
    for file, keys in sorted(groups.items()):
        local_weights = {}
        for key in sorted(keys):
            if key.endswith(".ple_embedding.ngram_embedding.weight"):
                local, split = ple.weight, [ple.offset, ple.offset + ple.rows]
                with safe_open(args.weights / file, framework="pt", device="cpu") as original:
                    shape = original.get_slice(key).get_shape()
            else:
                local, span = local_view(state[key], rank, world)
                shape = list(state[key].shape)
                split = None if span is None else [min(span.start, shape[0]), min(span.stop, shape[0])]
            if split is None and rank:
                continue
            dtype = torch.bfloat16 if local.is_floating_point() else local.dtype
            local_weights[key] = local.detach().to(device="cpu", dtype=dtype).contiguous()
            shapes[key] = {"shape": shape, "slice": split}
        if local_weights:
            save_file(local_weights, rank_folder / file)
    (rank_folder / "slices.json").write_text(json.dumps(shapes), encoding="utf-8")
    if projected is not None:
        projected.export(root)
    dist.barrier()
    if rank == 0:
        complete = {"world": world, "mode": args.mode, "revision": REVISION, "lr": args.lr,
                    "expert_lr": args.expert_lr if args.expert_lr is not None else args.lr,
                    "kl": args.kl, "steps": args.steps}
        (root / "train-export.json").write_text(json.dumps(complete) + "\n", encoding="utf-8")


def stitch_text(source, shards, final, metadata, *, omit_experts=False):
    final.mkdir()
    original = json.loads((source / INDEX).read_bytes())
    text = {k: v for k, v in original["weight_map"].items()
            if not (omit_experts or metadata["mode"] == "vq4") or not PROJECTION.fullmatch(k)}
    rank_dirs = [shards / f"rank{r:02d}" for r in range(metadata["world"])]
    slices = [json.loads((folder / "slices.json").read_bytes()) for folder in rank_dirs]
    groups = defaultdict(list)
    for name, file in text.items():
        groups[file].append(name)
    total_size = 0
    for file, names in sorted(groups.items()):
        values = {}
        with ExitStack() as stack:
            source_weights = stack.enter_context(safe_open(source / file, framework="pt", device="cpu"))
            handles = [stack.enter_context(safe_open(path / file, framework="pt", device="cpu"))
                       if (path / file).is_file() else None for path in rank_dirs]
            for key in sorted(names):
                position = 0
                entries = [description[key] for description in slices if key in description]
                if entries[0]["slice"] is None:
                    tensor = handles[0].get_tensor(key)
                else:
                    tensor = torch.empty(entries[0]["shape"], dtype=handles[0].get_tensor(key).dtype)
                    for index, description in enumerate(slices):
                        begin, end = description[key]["slice"]
                        if list(tensor.shape) != description[key]["shape"]:
                            raise ValueError(f"Inconsistent tensor shape: {key} rank {index}")
                        chunk = handles[index].get_tensor(key)
                        # Earlier FSDP receipts can place empty trailing chunks past the end.
                        if begin == end and position == tensor.shape[0] and begin >= position and chunk.shape[0] == 0:
                            continue
                        if (begin != position or not begin <= end <= tensor.shape[0]
                                or chunk.shape != tensor[begin:end].shape or chunk.dtype != tensor.dtype):
                            raise ValueError(f"Missing, overlapping, or inconsistent slice: {key} rank {index}")
                        tensor[begin:end].copy_(chunk)
                        position = end
                    if position != tensor.shape[0]:
                        raise ValueError(f"Incomplete shard coverage: {key}")
                if ".ple_embedding." in key and key.rsplit(".", 1)[1] in PLE_INTEGER_FIELDS:
                    reference = source_weights.get_tensor(key)
                    if tensor.dtype != reference.dtype or not torch.equal(tensor, reference):
                        raise ValueError(f"Checkpoint changed the fixed PLE integer buffer: {key}")
                values[key] = tensor
                total_size += tensor.nbytes
            save_file(values, final / file)
    for file in source.iterdir():
        if file.is_file() and file.suffix != ".safetensors" and file.name not in (INDEX, RECEIPT):
            shutil.copy2(file, final / file.name)
    (final / INDEX).write_text(json.dumps({"metadata": {"total_size": total_size}, "weight_map": text}),
                               encoding="utf-8")
    receipt = json.loads((source / RECEIPT).read_bytes())
    receipt.update({"index_sha256": file_sha(final / INDEX), "num_text_tensors": len(text),
                    "full_sft": metadata})
    (final / RECEIPT).write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")


def stitch_experts(source, shards, final, metadata):
    original = FrozenExperts(source, verify=True)
    index = original.index
    changes = {"w2_codes": 0, "w4_bytes": 0, "w8_codes": 0}
    final.mkdir()
    for filename, info in sorted(index["files"].items()):
        base = load_numpy(source / filename)
        parts = [load_numpy(shards / f"expert-rank{rank:02d}" / filename) for rank in range(metadata["world"])]
        for key in sorted(parts[0]):
            updated = np.concatenate([part[key] for part in parts], axis=0)
            if updated.shape != base[key].shape or updated.dtype != base[key].dtype:
                raise ValueError(f"Unexpected packed shape change: {filename}:{key}")
            kind = {"codes": "w2_codes", "w4": "w4_bytes", "w8": "w8_codes"}[key.rsplit(".", 1)[1]]
            changes[kind] += int(np.count_nonzero(updated != base[key]))
            base[key] = updated
        path = final / filename
        save_numpy(base, path, metadata={"scale_codec": index["scale_codec"]})
        info.update({"training_parent_sha256": info["sha256"], "sha256": file_sha(path), "bytes": path.stat().st_size})
    index["training_parent_index_sha256"] = original.digest
    index["full_sft"] = metadata
    index["packed_payload_changes"] = changes
    index["packed_storage_bytes"] = sum(item["bytes"] for item in index["files"].values())
    index["actual_bits_per_routed_weight"] = (8 * index["packed_storage_bytes"]) / (40 * 256 * 3 * 2048 * 512)
    (final / "sidecar-index.json").write_text(json.dumps(index, indent=2) + "\n", encoding="utf-8")
    return changes


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("source", "ranks", "output", "experts"):
        parser.add_argument("--" + name, type=Path, required=name != "experts")
    args = parser.parse_args()
    torch.set_num_threads(6)
    metadata = json.loads((args.ranks / "train-export.json").read_bytes())
    if args.output.exists():
        raise FileExistsError(args.output)
    work = args.output.with_name(args.output.name + ".partial")
    work.mkdir()
    stitch_text(args.source, args.ranks, work / "text-base", metadata)
    if metadata["mode"] == "vq4":
        changes = stitch_experts(args.experts, args.ranks, work / "experts", metadata)
        metadata.update({"packed_payload_changes": changes,
                         "expert_index_sha256": file_sha(work / "experts/sidecar-index.json")})
    metadata["text_index_sha256"] = file_sha(work / "text-base" / INDEX)
    (work / "model-bundle.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    work.rename(args.output)
    print(json.dumps(metadata), flush=True)


if __name__ == "__main__":
    main()
