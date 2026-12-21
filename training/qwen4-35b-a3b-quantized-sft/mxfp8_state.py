# SPDX-License-Identifier: AGPL-3.0-only
"""CPU optimizer state and lossless model checkpoints for the MXFP8 training path."""

import json

import torch
import torch.distributed as dist
import torch.distributed.checkpoint as dcp
from torch.distributed.tensor import DTensor

from runtime import REVISION


def local(tensor):
    return tensor.to_local() if isinstance(tensor, DTensor) else tensor


def check_update(model, device):
    """Require the requested native calls and finite gradients on every rank."""
    calls = model.mx8.calls
    valid = calls["forward"] > 0 and calls["forward"] >= calls["dx"] == calls["dw"]
    valid = valid and (calls["dx"] == 0 if model.mx8.bf16_backward else calls["dx"] > 0)
    for param in model.parameters():
        if param.grad is None:
            continue
        grad = local(param.grad)
        if grad.numel():
            # Bound the temporary mask for the large host-side PLE shard.
            chunks = grad.split(65536) if grad.device.type == "cpu" and grad.ndim else (grad,)
            if not all(torch.isfinite(part).all().item() for part in chunks):
                valid = False
    flag = torch.tensor([int(valid)], device=device, dtype=torch.int32)
    dist.all_reduce(flag, op=dist.ReduceOp.MIN)
    if not flag.item():
        raise RuntimeError("Nonfinite gradient or missing native MXFP8 projections")


class HostAdamW:
    """Update rank-local FP32 shards on the CPU, then copy them back before the next forward."""

    def __init__(self, params, lr):
        self.shards = []
        for param in params:
            if param.dtype != torch.float32:
                raise TypeError("HostAdamW expects FP32 master parameters")
            master = torch.nn.Parameter(local(param).detach().to(device="cpu", copy=True))
            self.shards.append((param, master))
        self.optimizer = torch.optim.AdamW([p for _, p in self.shards], lr=lr, foreach=False, fused=False)
        self.param_groups = self.optimizer.param_groups

    def zero_grad(self, *, set_to_none):
        self.optimizer.zero_grad(set_to_none=set_to_none)
        for param, _ in self.shards:
            param.grad = None

    @torch.no_grad()
    def step(self):
        for param, master in self.shards:
            if param.grad is not None:
                master.grad = local(param.grad).detach().cpu()
                param.grad = None
        self.optimizer.step()
        for param, master in self.shards:
            if master.grad is not None:
                local(param).copy_(master)


def model_state(model):
    # The vocabulary is already sharded. DCP would treat its CPU shard as replicated.
    state = {k: v for k, v in model.state_dict().items() if ".ple_embedding." not in k}
    return {"model": state}


def save_candidate(model, ple, directory, rank):
    directory.mkdir(parents=True, exist_ok=True)
    dcp.save(model_state(model), checkpoint_id=directory / "model")
    torch.save(ple.weight.detach().cpu(), directory / f"ple-rank{rank}.pt")
    dist.barrier()


@torch.no_grad()
def load_selected(model, ple, root, rank, world):
    selection = json.loads((root / "selected.json").read_bytes())
    if selection["revision"] != REVISION or selection["world"] != world:
        raise ValueError("Wrong MXFP8 source revision or checkpoint world size")
    directory = root / f"step-{selection['step']:03d}"
    shard = torch.load(directory / f"ple-rank{rank}.pt", map_location="cpu", weights_only=True)
    if shard.shape != ple.weight.shape or shard.dtype != torch.float32 or not shard.isfinite().all().item():
        raise ValueError("Unexpected CPU PLE shard")
    state = model_state(model)
    dcp.load(state, checkpoint_id=directory / "model")
    ple.weight.copy_(shard)
    dist.barrier()
    return selection
