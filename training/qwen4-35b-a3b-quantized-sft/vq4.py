# SPDX-License-Identifier: AGPL-3.0-only
"""Read and project shared VQ4 G32 expert weights."""
import hashlib
import json
import re
import time
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
from pathlib import Path

import numpy as np
import torch.distributed as dist
from safetensors.numpy import load_file, save_file
import torch

from runtime import REVISION, local_view
SCALE_CODEC = "qwen4-shared-vq4-g32-e8m0-delta3-v1"
PROJECTION = re.compile(r"model\.language_model\.layers\.(\d+)\.mlp\.experts\.(gate_up_proj|down_proj)")
FP4 = np.asarray([0, 0.5, 1, 1.5, 2, 3, 4, 6], np.float32)
VALUES = np.arange(256, dtype=np.int16)
EXPONENT = (VALUES >> 3) & 15
MANTISSA = VALUES & 7
FP8 = np.where(EXPONENT == 0, MANTISSA / 512, np.ldexp(1 + MANTISSA / 8, EXPONENT - 7))
FP8 = (FP8 * np.where(VALUES & 128, -1, 1)).astype(np.float32)
FP8[[127, 255]] = np.nan


def file_sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def require(condition, message):
    if not condition:
        raise ValueError(message)


def unpack_exponents(data, projection, span, n, groups):
    key = projection + ".exponent"
    base = data[key + "_base"]
    packed = data[key + "_delta"]
    require(base.ndim == 2 and base.shape[1] == n and base.dtype == np.uint8, "Invalid exponent bases")
    require(groups % 8 == 0 and packed.shape == (*base.shape, groups * 3 // 8)
            and packed.dtype == np.uint8, "Invalid 3-bit scale stream")
    selected = packed[span].reshape(*base[span].shape, -1, 3).astype(np.uint32)
    words = selected[..., 0] | (selected[..., 1] << 8) | (selected[..., 2] << 16)
    digits = ((words[..., None] >> np.arange(0, 24, 3, dtype=np.uint32)) & 7).reshape(
        *base[span].shape, groups).astype(np.int16)
    exponent = (digits + base[span, :, None]).copy()
    positions = data.get(projection + ".escape_pos")
    overrides = data.get(projection + ".escape_values")
    require((positions is None) == (overrides is None), "Incomplete sparse exponent escape stream")
    if positions is None:
        require(np.all(exponent < 255), "Invalid E8M0 exponent")
        return exponent
    require(positions.ndim == overrides.ndim == 1 and positions.size == overrides.size
            and np.issubdtype(positions.dtype, np.integer) and overrides.dtype == np.uint8,
            "Invalid sparse exponent escape stream")
    if positions.size:
        start, end = span.start * n * groups, span.stop * n * groups
        require(np.all(positions[:-1] < positions[1:]) and positions[0] >= 0
                and positions[-1] < base.size * groups, "Unordered or out-of-range exponent escapes")
        lo, hi = np.searchsorted(positions, [start, end])
        exponent.reshape(-1)[positions[lo:hi].astype(np.int64) - start] = overrides[lo:hi]
    require(np.all(exponent < 255), "Invalid E8M0 exponent")
    return exponent


def decode_projection(data, name, span):
    n, k = (2048, 256) if name == "down" else (256, 2048)
    precision = data[name + ".precision"]
    require(precision.shape == (256,) and np.isin(precision, (2, 4, 8)).all(), "Invalid expert precision map")
    output = np.empty((span.stop - span.start, n, k), dtype=np.float32)
    for bits in (2, 4, 8):
        mask = precision == bits
        local_mask = mask[span]
        start = int(mask[:span.start].sum())
        selected = int(local_mask.sum())
        end = start + selected
        if not selected:
            continue
        ranks = slice(start, end)
        if bits == 2:
            table, codes = data[name + ".table"], data[name + ".codes"]
            require(table.shape == (256, 4) and table.dtype == codes.dtype == np.uint8
                    and codes.shape == (int(mask.sum()), n, k // 4), "Invalid VQ4 table or index shape")
            values = FP8[table[codes[ranks]]].reshape(selected, n, k // 32, 32)
            exponent = unpack_exponents(data, name, ranks, n, k // 32)
            decoded = np.ldexp(values, exponent[..., None] - 127).reshape(selected, n, k)
        elif bits == 4:
            payload, scale = data[name + ".w4"], data[name + ".s4"]
            require(payload.shape == (int(mask.sum()), n, k // 2)
                    and scale.shape == (int(mask.sum()), n, k // 32)
                    and payload.dtype == scale.dtype == np.uint8, "Invalid W4 packing")
            packed = payload[ranks]
            codes = np.stack((packed & 15, packed >> 4), axis=-1).reshape(selected, n, k // 32, 32)
            values = FP4[codes & 7] * np.where(codes & 8, np.float32(-1), np.float32(1))
            decoded = np.ldexp(values, scale[ranks].astype(np.int16)[..., None] - 127).reshape(selected, n, k)
        else:
            payload, scale = data[name + ".w8"], data[name + ".s8"]
            require(payload.shape == (int(mask.sum()), n, k)
                    and scale.shape == (int(mask.sum()), n // 128, k // 128)
                    and payload.dtype == np.uint8 and scale.dtype == np.float32, "Invalid native W8 packing")
            values = FP8[payload[ranks]].reshape(selected, n // 128, 128, k // 128, 128)
            decoded = (values * scale[ranks, :, None, :, None]).reshape(selected, n, k)
        require(np.isfinite(decoded).all(), f"Nonfinite reconstruction of {name} W{bits}")
        output[local_mask] = decoded
    return output


class FrozenExperts:
    def __init__(self, root, verify=False):
        self.root = Path(root)
        self.index_path = self.root / "sidecar-index.json"
        index = json.loads(self.index_path.read_bytes())
        require(index["source_revision"] == REVISION and index["tensor_parallel"] == 2
                and index["group_size"] == 32 and index["scale_codec"] == SCALE_CODEC
                and index["exact_roundtrip_verified"] is True and index["unchanged_tensors_verified"] is True
                and set(index["layers"]) == set(range(40)), "Unexpected sidecar identity")
        names = {f"layer-{layer:02d}-tp{rank}.safetensors" for layer in range(40) for rank in (0, 1)}
        require(set(index["files"]) == names, "Expected all 80 G32 sidecar files")
        self.index = index
        self.digest = file_sha(self.index_path)
        if verify:
            for name, item in index["files"].items():
                file = self.root / name
                require(file.stat().st_size == item["bytes"] and file_sha(file) == item["sha256"],
                        f"Sidecar failed manifest verification: {name}")

    @lru_cache(maxsize=2)
    def rank(self, layer, tp_rank):
        return load_file(self.root / f"layer-{layer:02d}-tp{tp_rank}.safetensors")

    def __call__(self, key, span):
        match = PROJECTION.fullmatch(key)
        require(match is not None and span is not None and 0 <= span.start < span.stop <= 256,
                "Only contiguous expert shards are supported")
        layer, projection = int(match[1]), match[2]
        a, b = self.rank(layer, 0), self.rank(layer, 1)
        names = ("down",) if projection == "down_proj" else ("gate", "up")
        for name in names:
            require(np.array_equal(a[name + ".precision"], b[name + ".precision"]), "TP precision maps differ")
        parts = [torch.from_numpy(decode_projection(shard, name, span)).to(torch.bfloat16)
                 for name in names for shard in (a, b)]
        return torch.cat(parts, dim=-1 if projection == "down_proj" else -2)


def nearest_codes(values, table, initial):
    """Use the original Voronoi cell when it is provably nearest."""
    distances = np.square(table[:, None, :] - table[None, :, :]).sum(axis=-1)
    np.fill_diagonal(distances, np.inf)
    # Identical entries do not change a value or its stored code.
    distances[distances == 0] = np.inf
    radius2 = distances.min(axis=1) * 0.25
    old = table[initial]
    error = np.square(values - old).sum(axis=-1)
    result = initial.copy()
    candidates = np.flatnonzero(error.reshape(-1) >= radius2[initial].reshape(-1))
    source = values.reshape(-1, 4)
    codes = result.reshape(-1)
    for start in range(0, len(candidates), 2048):
        select = candidates[start:start + 2048]
        cost = np.square(source[select, None, :] - table[None, :, :]).sum(axis=-1)
        new = cost.argmin(axis=1)
        better = cost[np.arange(len(select)), new] < error.reshape(-1)[select]
        codes[select[better]] = new[better]
    return result


def nearest_codes_npu(weights, level, table, original, device):
    """Filter on NPU and resolve the uncertified boundaries with the CPU reference."""
    distances = np.square(table[:, None, :] - table[None, :, :]).sum(axis=-1)
    np.fill_diagonal(distances, np.inf)
    distances[distances == 0] = np.inf
    radius = torch.from_numpy(distances.min(axis=1) * np.float32(0.24999)).to(device)
    centers = torch.from_numpy(table).to(device)
    output, codes = [], []
    for offset in range(0, len(weights), 4):
        region = slice(offset, offset + 4)
        u = torch.from_numpy(weights[region]).to(device).reshape(*level[region].shape, 8, 4)
        inv_scale = torch.from_numpy(np.ldexp(np.ones_like(level[region], dtype=np.float32), -level[region])).to(device)
        normalized = (u * inv_scale[..., None, None]).reshape(-1, 4)
        initial = original[region]
        indices = torch.from_numpy(initial.reshape(-1).astype(np.int32)).to(device)
        selected = centers.index_select(0, indices)
        error = (normalized - selected).square().sum(dim=1)
        candidate = torch.nonzero(error >= radius.index_select(0, indices), as_tuple=False).reshape(-1)
        if candidate.numel():
            possibly_changed = candidate.cpu().numpy()
            updates = nearest_codes(normalized.index_select(0, candidate).cpu().numpy(),
                                    table, initial.reshape(-1)[possibly_changed])
            indices.index_copy_(0, candidate, torch.from_numpy(updates.astype(np.int32)).to(device))
            selected = centers.index_select(0, indices)
        decoded = selected.reshape(u.shape) / inv_scale[..., None, None]
        output.append(decoded.reshape(weights[region].shape).cpu().numpy())
        codes.append(indices.to(torch.uint8).reshape(initial.shape).cpu().numpy())
    return np.concatenate(output), np.concatenate(codes)


def quantize_plane(master, source, name, span, device=None):
    precision = source[name + ".precision"]
    _, n, k = master.shape
    restored = np.empty(master.shape, dtype=np.float32)
    payloads = {}
    flips = area = 0
    for bits, field in ((2, "codes"), (4, "w4"), (8, "w8")):
        mask = precision == bits
        chosen = mask[span]
        begin = int(mask[:span.start].sum())
        count = int(chosen.sum())
        indexes = slice(begin, begin + count)
        key = name + "." + field
        original = source[key][indexes]
        if not count:
            payloads[key] = original.copy()
            continue
        weights = master[chosen]
        if bits == 2:
            level = unpack_exponents(source, name, indexes, n, k // 32) - 127
            table = FP8[source[name + ".table"]]
            if device is None:
                values = np.ldexp(weights.reshape(count, n, k // 32, 8, 4), -level[..., None, None])
                selected = nearest_codes(values, table, original.reshape(count, n, k // 32, 8))
                output = np.ldexp(table[selected], level[..., None, None]).reshape(count, n, k)
                packed = selected.reshape(original.shape)
            else:
                output, packed = nearest_codes_npu(weights, level, table, original, device)
        elif bits == 4:
            level = source[name + ".s4"][indexes].astype(np.int16) - 127
            values = np.ldexp(weights.reshape(count, n, k // 32, 32), -level[..., None])
            threshold = (FP4[1:] + FP4[:-1]) * 0.5
            magnitude = np.searchsorted(threshold, np.abs(values)).astype(np.uint8)
            code = magnitude | (np.signbit(values).astype(np.uint8) << 3)
            output = np.ldexp(np.copysign(FP4[magnitude], values), level[..., None]).reshape(count, n, k)
            flat = code.reshape(count, n, k)
            packed = flat[..., ::2] | (flat[..., 1::2] << 4)
        else:
            level = source[name + ".s8"][indexes, :, None, :, None]
            tiles = weights.reshape(count, n // 128, 128, k // 128, 128)
            values = np.clip(tiles / level, -448.0, 448.0)
            packed = torch.from_numpy(values.reshape(weights.shape)).to(torch.float8_e4m3fn).view(torch.uint8).numpy()
            output = (FP8[packed].reshape(tiles.shape) * level).reshape(weights.shape)
        if not np.isfinite(output).all():
            raise ValueError(f"Nonfinite VQ4 projection for {name} {bits}-bit arm")
        restored[chosen] = output
        payloads[key] = packed
        if bits == 2:
            flips += int(np.count_nonzero(packed != original))
            area += packed.size
    return restored, payloads, flips, area


class ProjectedExperts:
    def __init__(self, model, source, rank, world):
        self.source = source
        self.rank = rank
        self.world = world
        self.experts = []
        self.payloads = {}
        self.fast_device = None
        self.masters = []
        self.device_parameter_ids = set()
        for key, param in sorted(model.named_parameters()):
            if match := PROJECTION.fullmatch(key):
                local, span = local_view(param, rank, world)
                if span is None or local.dtype is not torch.float32:
                    raise ValueError(f"Expected an FSDP2 FP32 master shard for {key}")
                master = torch.nn.Parameter(local.detach().cpu().contiguous())
                self.experts.append((int(match[1]), match[2], span, param, master))
                self.masters.append(master)
                self.device_parameter_ids.add(id(param))
        if len(self.experts) != 80:
            raise ValueError("Expected every routed expert tensor to participate in full SFT")

    def take_gradients(self):
        for _, _, _, parameter, master in self.experts:
            if parameter.grad is None:
                raise ValueError("Missing routed expert gradient")
            master.grad = parameter.grad.to_local().detach().cpu().contiguous()
            parameter.grad = None
            if not torch.isfinite(master.grad).all().item():
                raise ValueError("Nonfinite routed expert gradient")

    @torch.no_grad()
    def project(self):
        flips = area = 0
        device = None
        started = time.monotonic()
        with ThreadPoolExecutor(max_workers=4) as pool:
            for index, (layer, name, span, param, master) in enumerate(self.experts, 1):
                down = name == "down_proj"
                parts = master.detach().numpy()
                axes = 2 if down else 1
                restored, pending = [], []
                names = ("down",) if down else ("gate", "up")
                for family_index, family in enumerate(names):
                    for tp in (0, 1):
                        first = (family_index * 2 + tp) * 256
                        plane = parts[..., first:first + 256] if down else parts[:, first:first + 256, :]
                        values = self.source.rank(layer, tp)
                        if self.fast_device is None:
                            future = pool.submit(quantize_plane, plane, values, family, span)
                        else:
                            future = quantize_plane(plane, values, family, span, self.fast_device)
                        pending.append((tp, future))
                for tp, future in pending:
                    values, payload, changed, total = future.result() if self.fast_device is None else future
                    self.payloads.setdefault((layer, tp), {}).update(payload)
                    restored.append(torch.from_numpy(values).bfloat16())
                    flips += changed
                    area += total
                target = param.to_local()
                target.copy_(torch.cat(restored, dim=axes))
                device = target.device
                master.grad = None
                if self.rank == 0 and index % 20 == 0:
                    print(json.dumps({"expert_projections_completed": index, "of": 80,
                                      "seconds": time.monotonic() - started}), flush=True)
        self.source.rank.cache_clear()
        stats = torch.tensor((flips, area), dtype=torch.int64, device=device)
        dist.all_reduce(stats)
        changed, total = stats.tolist()
        return {"w2_indices_changed_from_base": changed, "w2_indices": total}

    def export(self, root):
        path = root / f"expert-rank{self.rank:02d}"
        path.mkdir()
        for (layer, tp), values in sorted(self.payloads.items()):
            save_file(values, path / f"layer-{layer:02d}-tp{tp}.safetensors")


class ExpertAdamW(torch.optim.AdamW):
    """Apply a smaller AdamW parameter step to stored W4/W8 expert planes."""

    def __init__(self, projected, w2_lr, other_lr):
        super().__init__(projected.masters, lr=w2_lr, foreach=False, fused=False)
        self.ratio = other_lr / w2_lr
        self.masks = []
        for layer, name, shard, _, master in projected.experts:
            down = name == "down_proj"
            values = master.detach().numpy()
            for index, family in enumerate(("down",) if down else ("gate", "up")):
                for tp in (0, 1):
                    part = (index * 2 + tp) * 256
                    plane = values[..., part:part + 256] if down else values[:, part:part + 256, :]
                    mask = projected.source.rank(layer, tp)[family + ".precision"][shard] != 2
                    if mask.any():
                        self.masks.append((plane, mask))
        projected.source.rank.cache_clear()

    @torch.no_grad()
    def step(self, closure=None):
        previous = [plane[mask].copy() for plane, mask in self.masks]
        loss = super().step(closure)
        # Rescale the parameter delta, since scaling the gradient alone is largely cancelled by AdamW.
        for (plane, mask), old in zip(self.masks, previous, strict=True):
            plane[mask] = old + (plane[mask] - old) * self.ratio
        return loss
