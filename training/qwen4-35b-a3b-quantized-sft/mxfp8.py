# SPDX-License-Identifier: AGPL-3.0-only
"""Native MXFP8 projections for the two Qwen4 routed-expert matrices."""

import math
from collections import Counter, defaultdict
from dataclasses import dataclass, field

import torch


FP8 = torch.float8_e4m3fn
BUCKET_LIMIT = 16


def pack_weight(weight, transpose=False):
    """Use the same E8M0 exponent in both orientations of each 32x32 tile."""
    if weight.dtype != torch.float32:
        raise TypeError("MXFP8 needs the FP32 expert shard before FSDP downcasting")
    if transpose:
        weight = weight.transpose(-2, -1).contiguous()
    batch, rows, cols = weight.shape
    if rows % 64 or cols % 64:
        raise ValueError("Both axes need complete pairs of 32-element groups")
    blocks = weight.reshape(batch, rows // 32, 32, cols // 32, 32)
    peak = blocks.abs().amax(dim=(2, 4))
    # Avoid a subnormal divisor on zero tiles. Only the scale is shared.
    exponent = (peak.clamp_min(2.0**-120) / 448.0).log2().ceil().clamp(-100, 127)
    normalized = blocks / exponent.exp2()[:, :, None, :, None]
    if not torch.isfinite(normalized).all().item():
        raise FloatingPointError("Nonfinite MXFP8 expert weights")
    codes = normalized.reshape_as(weight).clamp(-448, 448).to(FP8)
    scales = (exponent.to(torch.int32) + 127).to(torch.uint8)
    scales = scales[:, :, None, :].expand(-1, -1, 32, -1).reshape(batch, rows, cols // 64, 2)
    return codes, scales.contiguous()


def pack_rows(x, algorithm=0):
    import torch_npu

    return torch_npu.npu_dynamic_mx_quant(x.contiguous(), dst_type=FP8, scale_alg=algorithm)


def rotate(x):
    """Normalized Hadamard on 32-token groups. Applying it to both dW operands preserves their dot product."""
    y = x.float()
    for half in (1, 2, 4, 8, 16):
        a, b = y.reshape(*y.shape[:-1], -1, 2, half).unbind(dim=-2)
        y = torch.cat((a + b, a - b), dim=-1).reshape_as(x)
    return (y * (1 / math.sqrt(32))).to(x.dtype)


def buckets(counts, device):
    """Group active experts by padded token count, retaining their original output slots."""
    groups = defaultdict(list)
    offset = 0
    for i, n in enumerate(counts):
        groups[(n + 31) // 32 * 32].append((i, offset, n))
        offset += n
    for length, entries in sorted(groups.items()):
        for start in range(0, len(entries), BUCKET_LIMIT):
            ids, offsets, sizes = zip(*entries[start:start + BUCKET_LIMIT])
            positions = torch.arange(length, device=device)[None, :]
            keep = positions < torch.tensor(sizes, device=device)[:, None]
            source = torch.tensor(offsets, device=device)[:, None] + positions
            yield ids, torch.tensor(ids, device=device), sizes, source.clamp_max(offset - 1), keep


def gather(x, source, keep):
    rows = x.index_select(0, source.flatten()).reshape(*source.shape, x.size(-1))
    return rows.masked_fill(~keep.unsqueeze(-1), 0)


class OrderedDispatch(torch.autograd.Function):
    """Assign unique slots before adding the top-k input gradients in a fixed order."""

    @staticmethod
    def forward(ctx, hidden, order, fanout):
        ctx.save_for_backward(order)
        ctx.fanout = fanout
        return hidden.index_select(0, order // fanout)

    @staticmethod
    def backward(ctx, grad):
        order, = ctx.saved_tensors
        restored = torch.empty_like(grad).index_copy(0, order, grad)
        by_token = restored.reshape(-1, ctx.fanout, grad.shape[-1])
        total = by_token[:, 0].float().clone()
        for slot in range(1, ctx.fanout):
            total = total + by_token[:, slot].float()
        return total.to(grad.dtype), None, None


@dataclass
class MXFP8:
    bf16_backward: bool = False
    ordered_input_grad: bool = False
    calls: Counter = field(default_factory=Counter)

    def matmul(self, name, left, right):
        import torch_npu

        scale_type = torch_npu.float8_e8m0fnu
        for codes, scales in (left, right):
            shape = (*codes.shape[:-1], (codes.size(-1) + 63) // 64, 2)
            if codes.dtype != FP8 or scales.dtype not in (torch.uint8, scale_type) or scales.shape != shape:
                raise TypeError("Expected E4M3 operands with paired G32 E8M0 scales")
        a, sa = left
        b, sb = right
        dtype = torch.float32 if name == "dw" else torch.bfloat16
        result = torch_npu.npu_quant_matmul(
            a, b.transpose(-1, -2), sb.transpose(-3, -2), pertoken_scale=sa,
            scale_dtype=scale_type, pertoken_scale_dtype=scale_type,
            group_sizes=[1, 1, 32], output_dtype=dtype,
        )
        if result.dtype != dtype:
            raise TypeError(f"Unexpected MXFP8 {name} result type {result.dtype}")
        self.calls[name] += 1
        return result

    def product(self, x, weight, groups, *, dx=False):
        output = [None] * len(weight)
        for ids, selection, sizes, source, keep in groups:
            rows = gather(x, source, keep)
            selected = weight.index_select(0, selection)
            if dx and self.bf16_backward:
                block = torch.bmm(rows, selected.bfloat16())
            else:
                packed = pack_weight(selected, transpose=dx)
                block = self.matmul("dx" if dx else "forward", pack_rows(rows, int(dx)), packed)
            for idx, expert in enumerate(ids):
                output[expert] = block[idx, :sizes[idx]]
        return torch.cat(output)

    def weight_grad(self, grad, x, groups, shape):
        output = torch.empty(shape, device=x.device, dtype=torch.float32)
        for _, selection, _, source, keep in groups:
            dy = gather(grad, source, keep).transpose(-2, -1)
            xt = gather(x, source, keep).transpose(-2, -1)
            if self.bf16_backward:
                dw = torch.bmm(dy, xt.transpose(-2, -1)).float()
            else:
                # Only dY uses scale_alg=1. X keeps the forward quantizer.
                dw = self.matmul("dw", pack_rows(rotate(dy.contiguous()), 1), pack_rows(rotate(xt.contiguous())))
            output.index_copy_(0, selection, dw)
        return output


class Projection(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, weight, groups, policy):
        x = x.bfloat16()
        ctx.save_for_backward(x, weight)
        ctx.groups = groups
        ctx.policy = policy
        return policy.product(x, weight, groups)

    @staticmethod
    def backward(ctx, grad):
        x, weight = ctx.saved_tensors
        dy = grad.bfloat16()
        dx = ctx.policy.product(dy, weight, ctx.groups, dx=True) if ctx.needs_input_grad[0] else None
        dw = ctx.policy.weight_grad(dy, x, ctx.groups, weight.shape) if ctx.needs_input_grad[1] else None
        return dx, dw, None, None
