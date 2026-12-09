# SPDX-License-Identifier: AGPL-3.0-only
"""Convert trained Qwen4 expert shards to native E2M1/E8M0 packed storage."""
import argparse
import json
import os
from collections import defaultdict
from pathlib import Path

import torch
import torch_npu
from safetensors import safe_open
from safetensors.torch import save_file

from export_checkpoint import stitch_text
from runtime import native_linear
from vq4 import PROJECTION, REVISION, file_sha


def packed_linear(x, codes, scales):
    qx, sx = torch_npu.npu_dynamic_mx_quant(x.contiguous(), dst_type=torch.float8_e4m3fn)
    scale_dtype = torch_npu.float8_e8m0fnu
    return torch_npu.npu_quant_matmul(
        qx, codes.transpose(-1, -2), scales.transpose(-3, -2), pertoken_scale=sx,
        scale_dtype=scale_dtype, pertoken_scale_dtype=scale_dtype, output_dtype=torch.bfloat16,
        group_sizes=[0, 0, 32], x2_dtype=torch_npu.float4_e2m1fn_x2,
    )


def pack(shard, device):
    codes, scales = [], []
    for start in range(0, shard.get_shape()[0], 2):
        value = shard[start:start + 2]
        if value.dtype != torch.bfloat16 or value.shape[-1] % 32:
            raise ValueError("MXFP4 export expects BF16 weights with complete G32 groups")
        quant, scale = torch_npu.npu_dynamic_mx_quant(
            value.flatten(0, 1).contiguous().to(device), dst_type=torch_npu.float4_e2m1fn_x2,
        )
        quant, scale = quant.view(torch.uint8), scale.view(torch.uint8)
        if quant.shape[-1] * 2 != value.shape[-1]:
            raise ValueError("Native MXFP4 did not produce two E2M1 values per byte")
        if scale.numel() * 32 != value.numel():
            raise ValueError("Native MXFP4 did not produce one E8M0 scale per group")
        codes.append(quant.reshape(*value.shape[:2], *quant.shape[1:]).cpu())
        scales.append(scale.reshape(*value.shape[:2], *scale.shape[1:]).cpu())
    return torch.cat(codes), torch.cat(scales)


@torch.inference_mode()
def run(args, rank, world):
    receipt = json.loads((args.shards / "train-export.json").read_bytes())
    if ((receipt["mode"], receipt["revision"], receipt["world"]) != ("mxfp4", REVISION, world)
            or receipt["steps"] not in (24, 48, 72, 99) or world != 8):
        raise ValueError("Expected the selected MXFP4 full-SFT checkpoint")
    mapped = json.loads((args.source / "model.safetensors.index.json").read_bytes())["weight_map"]
    groups = defaultdict(list)
    for key, filename in mapped.items():
        if PROJECTION.fullmatch(key):
            groups[filename].append(key)
    root = args.output
    device = torch.device("npu", rank)
    shard_dir = args.shards / f"rank{rank:02d}"
    layouts = json.loads((shard_dir / "slices.json").read_bytes())
    destination = root / "experts" / f"rank{rank:02d}"
    destination.mkdir(parents=True)
    files = {}
    rng = torch.Generator().manual_seed(139 + rank)
    for filename, names in sorted(groups.items()):
        data, info = {}, {}
        with safe_open(shard_dir / filename, framework="pt", device="cpu") as input:
            for key in sorted(names):
                shape, span = (layouts[key][field] for field in ("shape", "slice"))
                codes, scales = pack(input.get_slice(key), device)
                if codes.shape[0] != span[1] - span[0] or len(shape) != 3:
                    raise ValueError(f"Inconsistent packed expert slice: {key}")
                data[key + ".codes"], data[key + ".scales"] = codes, scales
                info[key] = {"shape": shape, "slice": span}
        path = destination / filename
        save_file(data, path, metadata={"codes": "E2M1x2", "scales": "E8M0-G32"})
        # Reopen the actual artifact and check its native matmul against the training-time quantizer.
        with safe_open(path, framework="pt", device="cpu") as saved, \
                safe_open(shard_dir / filename, framework="pt", device="cpu") as input:
            for key in sorted(names):
                weight = input.get_slice(key)[0:1].squeeze(0).to(device)
                x = torch.randn((16, weight.shape[-1]), generator=rng, dtype=torch.bfloat16).to(device)
                codes = saved.get_slice(key + ".codes")[0:1].squeeze(0).to(device)
                scales = saved.get_slice(key + ".scales")[0:1].squeeze(0).to(device)
                if not torch.equal(packed_linear(x, codes, scales), native_linear(x, weight)):
                    raise ValueError(f"Native projection changed after packed reload: {key}")
        files[filename] = {"tensors": info, "bytes": path.stat().st_size, "sha256": file_sha(path)}
    keys = sum(len(value["tensors"]) for value in files.values())
    if keys != 80:
        raise ValueError("Expected packed gate/up and down shards for all 40 layers")
    (destination / "manifest.json").write_text(json.dumps(
        {"rank": rank, "files": files, "native_projection_exact": keys}) + "\n", encoding="utf-8")
    if rank == 0:
        stitch_text(args.source, args.shards, root / "text-base", receipt, omit_experts=True)
        (root / "model-bundle.json").write_text(json.dumps(receipt) + "\n", encoding="utf-8")
    print(json.dumps({"rank": rank, "native_projection_exact": keys}), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for path in ("source", "shards", "output"):
        parser.add_argument("--" + path, type=Path, required=True)
    rank, world = int(os.environ["LOCAL_RANK"]), int(os.environ["WORLD_SIZE"])
    torch.npu.set_device(rank)
    run(parser.parse_args(), rank, world)
